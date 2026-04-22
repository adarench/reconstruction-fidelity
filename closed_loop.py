"""Closed-Loop Alignment Control Experiment.

Enforces RF ≥ τ by retrying extraction with diverse strategies until
the threshold is met. Tests whether RF can serve as a reliable control
signal for ensuring high-quality state representations.

Retry strategy (ordered by cost):
  1. Standard CE prompt, temp=0.0 (deterministic baseline)
  2. Standard CE prompt, temp=0.7 (sampling diversity)
  3. Variant A prompt (field-first), temp=0.0
  4. Variant B prompt (step-by-step), temp=0.0
  5. Refinement prompt with feedback from best attempt
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

import config
from schemas import DatasetItem
from scoring import compute_fidelity, parse_answer, exact_match
from prompts import build_ce_phase1_prompt, build_ce_phase2_prompt
from alignment_optimization import build_refinement_prompt
from reranking import _build_variant_a_prompt, _build_variant_b_prompt, _parse_json_from_text
from llm import call_llm, call_llm_json

logger = logging.getLogger(__name__)

# Ordered retry strategies: (prompt_type, temperature)
ATTEMPT_STRATEGIES = [
    ("standard", 0.0),
    ("standard", 0.7),
    ("variant_a", 0.0),
    ("variant_b", 0.0),
    ("refinement", 0.0),
]


# ---------------------------------------------------------------------------
# Answer scoring (reused pattern)
# ---------------------------------------------------------------------------

def _score_answer(item: DatasetItem, predicted_answer: str) -> bool:
    if item["domain"] == "finqa":
        try:
            pred_str = predicted_answer.replace(",", "").replace("%", "").replace("$", "").strip()
            pred_num = float(pred_str)
            gold_num = float(item["answer"])
            tol = config.NUMERIC_TOLERANCES.get(("finqa", "final_answer"), 0.005)
            correct = abs(pred_num - gold_num) <= tol
            if not correct and abs(gold_num) < 1:
                correct = abs(pred_num / 100 - gold_num) <= tol
            if not correct and abs(gold_num) > 1:
                correct = abs(pred_num * 100 - gold_num) <= tol
            return correct
        except (ValueError, TypeError):
            return exact_match(predicted_answer, item["answer"])
    else:
        return exact_match(predicted_answer, item["answer"])


# ---------------------------------------------------------------------------
# Single trial
# ---------------------------------------------------------------------------

def _generate_attempt(
    item: DatasetItem,
    regime: str,
    strategy: str,
    temperature: float,
    best_state: dict | None = None,
    best_errors: dict | None = None,
    model: str | None = None,
) -> dict[str, Any] | None:
    """Generate one extraction attempt using the specified strategy."""
    if strategy == "standard":
        prompt = build_ce_phase1_prompt(item, regime)
    elif strategy == "variant_a":
        prompt = _build_variant_a_prompt(item, regime)
    elif strategy == "variant_b":
        prompt = _build_variant_b_prompt(item, regime)
    elif strategy == "refinement":
        if best_state and best_errors:
            prompt = build_refinement_prompt(item, regime, best_state, best_errors)
        else:
            prompt = build_ce_phase1_prompt(item, regime)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    if temperature > 0:
        raw = call_llm(prompt, model=model, temperature=temperature)
        state = _parse_json_from_text(raw)
    else:
        state = call_llm_json(prompt, model=model)

    return state if state else None


def run_closed_loop_trial(
    item: DatasetItem,
    regime: str = "R2",
    thresholds: list[float] | None = None,
    max_attempts: int = 5,
    model: str | None = None,
) -> dict[str, Any]:
    """Run closed-loop threshold enforcement for multiple thresholds.

    All attempts are shared across thresholds — an attempt that satisfies
    τ=0.7 also satisfies τ=0.5.
    """
    if thresholds is None:
        thresholds = [0.5, 0.7]

    # Generate all attempts (up to max_attempts)
    attempts = []
    best_state = None
    best_rf = -1.0
    best_errors = None

    strategies = ATTEMPT_STRATEGIES[:max_attempts]

    for strategy, temperature in strategies:
        try:
            state = _generate_attempt(
                item, regime, strategy, temperature,
                best_state=best_state, best_errors=best_errors,
                model=model,
            )

            if state is None:
                attempts.append({
                    "strategy": strategy,
                    "temp": temperature,
                    "rf_weighted": 0.0,
                    "rf_uniform": 0.0,
                    "valid": False,
                })
                continue

            rf_u, rf_w, f_scores, f_errors = compute_fidelity(
                state, item["ground_truth"], item["schema"],
                item["field_weights"], item["domain"],
            )

            attempts.append({
                "strategy": strategy,
                "temp": temperature,
                "rf_weighted": rf_w,
                "rf_uniform": rf_u,
                "valid": True,
            })

            if rf_w > best_rf:
                best_rf = rf_w
                best_state = state
                best_errors = f_errors

            # Early exit if highest threshold is met
            if rf_w >= max(thresholds):
                break

        except Exception as e:
            logger.warning("Attempt %s failed for %s: %s", strategy, item["id"], e)
            attempts.append({
                "strategy": strategy,
                "temp": temperature,
                "rf_weighted": 0.0,
                "valid": False,
                "error": str(e),
            })

    # For each threshold, find the first qualifying attempt or fall back to best
    threshold_results = {}
    for tau in thresholds:
        # Find first attempt meeting threshold
        selected_idx = None
        for i, att in enumerate(attempts):
            if att.get("valid") and att["rf_weighted"] >= tau:
                selected_idx = i
                break

        if selected_idx is not None:
            threshold_met = True
            n_attempts = selected_idx + 1
            selected_rf = attempts[selected_idx]["rf_weighted"]
        else:
            # Fallback to best RF
            threshold_met = False
            n_attempts = len(attempts)
            selected_rf = best_rf

        # Generate answer from selected/best state
        if best_state:
            phase2_prompt = build_ce_phase2_prompt(item, best_state)
            raw_output = call_llm(phase2_prompt, model=model)
            predicted_answer = parse_answer(raw_output, item["answer_choices"])
            correct = _score_answer(item, predicted_answer)
        else:
            predicted_answer = ""
            correct = False

        threshold_results[str(tau)] = {
            "n_attempts": n_attempts,
            "threshold_met": threshold_met,
            "selected_rf": selected_rf,
            "predicted_answer": predicted_answer,
            "correct": correct,
        }

    return {
        "item_id": item["id"],
        "domain": item["domain"],
        "regime": regime,
        "attempts": attempts,
        "thresholds": threshold_results,
    }


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def _checkpoint_path(output_dir: str) -> Path:
    return Path(output_dir) / "checkpoint.jsonl"


def _load_completed(output_dir: str) -> set[str]:
    cp = _checkpoint_path(output_dir)
    completed = set()
    if cp.exists():
        with open(cp, "r") as f:
            for line in f:
                try:
                    completed.add(json.loads(line)["item_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed


def _save_result(result: dict, output_dir: str) -> None:
    cp = _checkpoint_path(output_dir)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with open(cp, "a") as f:
        f.write(json.dumps(result, default=str) + "\n")


def run_closed_loop_experiment(
    items: list[DatasetItem],
    regime: str = "R2",
    thresholds: list[float] | None = None,
    max_attempts: int = 5,
    model: str | None = None,
    output_dir: str = "results/closed_loop",
    dry_run: bool = False,
) -> list[dict]:
    """Run closed-loop experiment with checkpointing."""
    if thresholds is None:
        thresholds = [0.5, 0.7]

    completed = _load_completed(output_dir)
    results = []
    total = len(items)
    done = 0

    logger.info(
        "Starting closed-loop experiment: %d items, regime=%s, thresholds=%s, max_attempts=%d",
        total, regime, thresholds, max_attempts,
    )

    for item in items:
        if item["id"] in completed:
            done += 1
            continue

        if dry_run:
            logger.info("[DRY RUN] Would run closed-loop: %s", item["id"])
            done += 1
            continue

        try:
            result = run_closed_loop_trial(
                item, regime=regime, thresholds=thresholds,
                max_attempts=max_attempts, model=model,
            )
            results.append(result)
            _save_result(result, output_dir)
            done += 1

            if done % 25 == 0:
                logger.info("Closed-loop progress: %d/%d", done, total)

        except Exception as e:
            logger.error("Failed closed-loop for %s: %s", item["id"], e)
            continue

    logger.info("Closed-loop experiment complete: %d trials", len(results))
    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_closed_loop_results(
    results: list[dict] | None = None,
    output_dir: str = "results/closed_loop",
) -> dict[str, Any]:
    """Compute summary statistics and generate plots."""
    if results is None:
        cp = _checkpoint_path(output_dir)
        results = [json.loads(l) for l in open(cp)]

    if not results:
        return {"error": "No results"}

    import pandas as pd

    analysis = {"n_total": len(results)}

    # Per-threshold summary
    all_thresholds = set()
    for r in results:
        all_thresholds.update(r["thresholds"].keys())

    summary_rows = []
    for tau in sorted(all_thresholds):
        for domain in ["all"] + sorted(set(r["domain"] for r in results)):
            if domain == "all":
                subset = results
            else:
                subset = [r for r in results if r["domain"] == domain]

            accs = [r["thresholds"][tau]["correct"] for r in subset if tau in r["thresholds"]]
            rfs = [r["thresholds"][tau]["selected_rf"] for r in subset if tau in r["thresholds"]]
            attempts = [r["thresholds"][tau]["n_attempts"] for r in subset if tau in r["thresholds"]]
            met = [r["thresholds"][tau]["threshold_met"] for r in subset if tau in r["thresholds"]]

            if accs:
                summary_rows.append({
                    "threshold": float(tau),
                    "domain": domain,
                    "accuracy": np.mean(accs),
                    "avg_rf": np.mean(rfs),
                    "avg_attempts": np.mean(attempts),
                    "success_rate": np.mean(met),
                    "n": len(accs),
                })

    analysis["summary"] = summary_rows

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(summary_rows).to_csv(out / "closed_loop_summary.csv", index=False)

    with open(out / "closed_loop_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Plots
    _plot_comparison(summary_rows, str(out / "closed_loop_comparison.png"))
    _plot_attempts_distribution(results, str(out / "attempts_distribution.png"))

    logger.info("Closed-loop analysis saved to %s", out)
    return analysis


def _plot_comparison(summary_rows: list[dict], output_path: str) -> None:
    """Bar chart comparing methods."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    import pandas as pd
    df = pd.DataFrame(summary_rows)
    df = df[df["domain"] != "all"]

    domains = sorted(df["domain"].unique())
    fig, axes = plt.subplots(1, len(domains), figsize=(7 * len(domains), 5), sharey=True)
    if len(domains) == 1:
        axes = [axes]

    colors = {"0.5": "#3498db", "0.7": "#e74c3c"}

    for ax, domain in zip(axes, domains):
        dom_df = df[df["domain"] == domain].sort_values("threshold")
        x = range(len(dom_df))
        bars = ax.bar(x, dom_df["accuracy"],
                      color=[colors.get(str(t), "#95a5a6") for t in dom_df["threshold"]],
                      edgecolor="black", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([f"τ={t}" for t in dom_df["threshold"]], fontsize=11)
        ax.set_title(domain, fontsize=13)
        ax.set_ylim(0, 1.05)

        for bar, row in zip(bars, dom_df.itertuples()):
            ax.annotate(
                f"{row.accuracy:.1%}\nRF={row.avg_rf:.2f}\n{row.avg_attempts:.1f} att.",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points", xytext=(0, 8),
                fontsize=8, ha="center",
            )

    axes[0].set_ylabel("Accuracy", fontsize=12)
    fig.suptitle("Closed-Loop Alignment Control", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()


def _plot_attempts_distribution(results: list[dict], output_path: str) -> None:
    """Histogram of attempts needed per threshold."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    thresholds = set()
    for r in results:
        thresholds.update(r["thresholds"].keys())

    fig, axes = plt.subplots(1, len(thresholds), figsize=(6 * len(thresholds), 4), sharey=True)
    if len(thresholds) == 1:
        axes = [axes]

    for ax, tau in zip(axes, sorted(thresholds)):
        attempts = [r["thresholds"][tau]["n_attempts"] for r in results if tau in r["thresholds"]]
        ax.hist(attempts, bins=range(1, 7), align="left", color="#3498db", edgecolor="black", alpha=0.8)
        ax.set_xlabel("Number of Attempts", fontsize=11)
        ax.set_title(f"τ = {tau}", fontsize=12)
        ax.set_xticks(range(1, 6))

    axes[0].set_ylabel("Count", fontsize=11)
    fig.suptitle("Attempts Distribution by Threshold", fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()
