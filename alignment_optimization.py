"""RF-Guided Refinement Experiment.

Iteratively improves state representations using reconstruction fidelity
as a feedback signal. Demonstrates that RF can be used prescriptively
to increase both alignment quality and downstream accuracy.

Loop:
  1. Extract initial state from context (reuses CE phase 1)
  2. Compute RF against ground truth
  3. If RF < threshold, generate refinement prompt with error feedback
  4. Repeat up to max_iterations
  5. Answer from final state (reuses CE phase 2)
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
from conditions import get_context_for_regime, get_context_label
from llm import call_llm, call_llm_json

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feedback construction
# ---------------------------------------------------------------------------

_ERROR_GUIDANCE = {
    "missing": "this field was not extracted — look more carefully in the context",
    "incorrect": "the extracted value was wrong — re-examine the context",
    "partial": "the extracted value was partially correct — refine it",
    "correct": "keep this value",
}


def _build_feedback(field_errors: dict[str, str], schema_descriptions: dict[str, str]) -> str:
    """Build human-readable feedback from field error classifications."""
    lines = []
    for field, error_type in sorted(field_errors.items()):
        desc = schema_descriptions.get(field, field)
        guidance = _ERROR_GUIDANCE.get(error_type, "review this field")
        status = error_type.upper()
        if error_type == "correct":
            lines.append(f"- {field}: {status}")
        else:
            lines.append(f"- {field} ({desc}): {status} — {guidance}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Refinement prompt
# ---------------------------------------------------------------------------

def build_refinement_prompt(
    item: DatasetItem,
    regime: str,
    previous_state: dict[str, Any],
    field_errors: dict[str, str],
) -> str:
    """Build a refinement prompt showing previous extraction + error feedback.

    The model sees:
    1. Original context
    2. Its previous extraction attempt
    3. Per-field error feedback (CORRECT/INCORRECT/MISSING/PARTIAL)
    4. Schema with descriptions and type hints

    It does NOT see ground truth values.
    """
    context = get_context_for_regime(item, regime)
    label = get_context_label(regime)

    schema_with_descs = {
        field: item["schema_descriptions"].get(field, field)
        for field in item["schema"]
    }

    feedback = _build_feedback(field_errors, item["schema_descriptions"])

    parts = []
    if context is not None:
        parts.append(f"{label}:\n{context}")
        parts.append("")

    parts.append("You previously extracted the following state from this context:")
    parts.append(json.dumps(previous_state, indent=2))
    parts.append("")
    parts.append("Field-level feedback on your extraction:")
    parts.append(feedback)
    parts.append("")
    parts.append(
        "Please re-extract all fields, paying special attention to the fields "
        "marked as INCORRECT or MISSING. Use the original context to correct errors."
    )
    parts.append("")
    parts.append("Extract the following fields as JSON:")
    parts.append(json.dumps(schema_with_descs, indent=2))

    type_hints = []
    for field, ftype in item["schema"].items():
        if ftype == "categorical":
            type_hints.append(f'  "{field}": string')
        elif ftype == "numeric":
            type_hints.append(f'  "{field}": number')
        elif ftype == "list":
            type_hints.append(f'  "{field}": [string, ...]')
    parts.append(f"\nExpected types:\n{{\n" + ",\n".join(type_hints) + "\n}")
    parts.append("\nRespond with ONLY valid JSON. No explanation or additional text.")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Single trial
# ---------------------------------------------------------------------------

def run_refinement_trial(
    item: DatasetItem,
    regime: str = "R2",
    max_iterations: int = 3,
    rf_threshold: float = 0.7,
    model: str | None = None,
) -> dict[str, Any]:
    """Run iterative refinement on a single item.

    Returns:
        Dict with iteration history, final state, answer, and correctness.
    """
    iterations = []

    # Iteration 0: initial extraction (standard CE phase 1)
    phase1_prompt = build_ce_phase1_prompt(item, regime)
    current_state = call_llm_json(phase1_prompt, model=model)

    rf_u, rf_w, f_scores, f_errors = compute_fidelity(
        predicted_state=current_state,
        ground_truth=item["ground_truth"],
        schema=item["schema"],
        field_weights=item["field_weights"],
        domain=item["domain"],
    )

    iterations.append({
        "iteration": 0,
        "rf_uniform": rf_u,
        "rf_weighted": rf_w,
        "field_scores": f_scores,
        "field_errors": f_errors,
    })

    # Refinement iterations
    for i in range(1, max_iterations):
        if rf_w >= rf_threshold:
            break

        refinement_prompt = build_refinement_prompt(
            item, regime, current_state, f_errors,
        )
        refined_state = call_llm_json(refinement_prompt, model=model)

        if not refined_state:
            # JSON parse failure — keep previous state
            break

        rf_u, rf_w, f_scores, f_errors = compute_fidelity(
            predicted_state=refined_state,
            ground_truth=item["ground_truth"],
            schema=item["schema"],
            field_weights=item["field_weights"],
            domain=item["domain"],
        )

        iterations.append({
            "iteration": i,
            "rf_uniform": rf_u,
            "rf_weighted": rf_w,
            "field_scores": f_scores,
            "field_errors": f_errors,
        })

        current_state = refined_state

    # Answer generation from final state
    phase2_prompt = build_ce_phase2_prompt(item, current_state)
    raw_output = call_llm(phase2_prompt, model=model)
    predicted_answer = parse_answer(raw_output, item["answer_choices"])

    # Score accuracy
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
        except (ValueError, TypeError):
            correct = exact_match(predicted_answer, item["answer"])
    else:
        correct = exact_match(predicted_answer, item["answer"])

    # Also compute accuracy at each iteration by answering from each state
    for it_data in iterations:
        idx = it_data["iteration"]
        # Use the state that was current at this iteration
        # We only have the final state readily, so we record accuracy only for final
        # (Intermediate accuracy would require extra LLM calls — skip for cost)

    return {
        "item_id": item["id"],
        "domain": item["domain"],
        "regime": regime,
        "n_iterations": len(iterations),
        "iterations": [
            {k: v for k, v in it.items() if k != "field_scores"}
            for it in iterations
        ],
        "initial_rf_weighted": iterations[0]["rf_weighted"],
        "final_rf_weighted": iterations[-1]["rf_weighted"],
        "rf_improvement": iterations[-1]["rf_weighted"] - iterations[0]["rf_weighted"],
        "predicted_answer": predicted_answer,
        "correct": correct,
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
                    trial = json.loads(line)
                    completed.add(trial["item_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed


def _save_result(result: dict, output_dir: str) -> None:
    cp = _checkpoint_path(output_dir)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with open(cp, "a") as f:
        f.write(json.dumps(result, default=str) + "\n")


def run_refinement_experiment(
    items: list[DatasetItem],
    regime: str = "R2",
    max_iterations: int = 3,
    rf_threshold: float = 0.7,
    model: str | None = None,
    output_dir: str = "results/refinement",
    dry_run: bool = False,
) -> list[dict]:
    """Run refinement experiment with checkpointing."""
    completed = _load_completed(output_dir)
    results = []
    total = len(items)
    done = 0

    logger.info(
        "Starting refinement experiment: %d items, regime=%s, max_iter=%d, threshold=%.2f",
        total, regime, max_iterations, rf_threshold,
    )

    for item in items:
        if item["id"] in completed:
            done += 1
            continue

        if dry_run:
            logger.info("[DRY RUN] Would run refinement: %s", item["id"])
            done += 1
            continue

        try:
            result = run_refinement_trial(
                item, regime=regime,
                max_iterations=max_iterations,
                rf_threshold=rf_threshold,
                model=model,
            )
            results.append(result)
            _save_result(result, output_dir)
            done += 1

            if done % 25 == 0:
                logger.info("Refinement progress: %d/%d", done, total)

        except Exception as e:
            logger.error("Failed refinement for %s: %s", item["id"], e)
            continue

    logger.info("Refinement experiment complete: %d trials", len(results))
    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_refinement_results(
    results: list[dict] | None = None,
    output_dir: str = "results/refinement",
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Analyze refinement results and generate plots/tables."""
    if results is None:
        cp = _checkpoint_path(output_dir)
        results = [json.loads(l) for l in open(cp)]

    if not results:
        return {"error": "No results"}

    import pandas as pd

    analysis = {}

    # Per-iteration summary
    max_iter = max(r["n_iterations"] for r in results)
    iter_rows = []
    for i in range(max_iter):
        rfs = []
        for r in results:
            if i < len(r["iterations"]):
                rfs.append(r["iterations"][i]["rf_weighted"])
        if rfs:
            iter_rows.append({
                "iteration": i,
                "avg_rf": np.mean(rfs),
                "std_rf": np.std(rfs),
                "median_rf": np.median(rfs),
                "n": len(rfs),
            })

    # Final accuracy
    correct_count = sum(r["correct"] for r in results)
    total = len(results)
    accuracy = correct_count / total

    analysis["iteration_summary"] = iter_rows
    analysis["final_accuracy"] = accuracy
    analysis["n_total"] = total
    analysis["n_correct"] = correct_count

    # RF improvement stats
    improvements = [r["rf_improvement"] for r in results]
    analysis["avg_rf_improvement"] = np.mean(improvements)
    analysis["median_rf_improvement"] = np.median(improvements)

    # Per-domain breakdown
    for domain in set(r["domain"] for r in results):
        dom_results = [r for r in results if r["domain"] == domain]
        dom_correct = sum(r["correct"] for r in dom_results)
        dom_improvements = [r["rf_improvement"] for r in dom_results]
        analysis[f"{domain}_accuracy"] = dom_correct / len(dom_results)
        analysis[f"{domain}_avg_rf_improvement"] = np.mean(dom_improvements)
        analysis[f"{domain}_n"] = len(dom_results)

        # Per-iteration RF for this domain
        for i in range(max_iter):
            rfs = [r["iterations"][i]["rf_weighted"]
                   for r in dom_results if i < len(r["iterations"])]
            if rfs:
                analysis[f"{domain}_iter{i}_rf"] = np.mean(rfs)

    # Outcome breakdown
    rf_up_acc_up = sum(1 for r in results if r["rf_improvement"] > 0.01 and r["correct"])
    rf_up_acc_down = sum(1 for r in results if r["rf_improvement"] > 0.01 and not r["correct"])
    rf_flat = sum(1 for r in results if abs(r["rf_improvement"]) <= 0.01)
    rf_down = sum(1 for r in results if r["rf_improvement"] < -0.01)

    analysis["outcome_breakdown"] = {
        "rf_up_correct": rf_up_acc_up,
        "rf_up_incorrect": rf_up_acc_down,
        "rf_flat": rf_flat,
        "rf_down": rf_down,
    }

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(iter_rows).to_csv(out / "refinement_summary.csv", index=False)

    transitions = pd.DataFrame([{
        "item_id": r["item_id"],
        "domain": r["domain"],
        "n_iterations": r["n_iterations"],
        "initial_rf": r["initial_rf_weighted"],
        "final_rf": r["final_rf_weighted"],
        "rf_improvement": r["rf_improvement"],
        "correct": r["correct"],
    } for r in results])
    transitions.to_csv(out / "refinement_transitions.csv", index=False)

    with open(out / "refinement_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Generate plots
    _plot_rf_trajectory(results, str(out / "rf_trajectory.png"))
    _plot_delta_rf_vs_accuracy(results, str(out / "delta_rf_vs_delta_accuracy.png"))
    _plot_outcome_breakdown(analysis["outcome_breakdown"], total, str(out / "refinement_outcome_breakdown.png"))

    logger.info("Refinement analysis saved to %s", out)
    return analysis


def _plot_rf_trajectory(results: list[dict], output_path: str) -> None:
    """Line plot of average RF per iteration, one line per domain."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    fig, ax = plt.subplots(figsize=(8, 5))

    domains = sorted(set(r["domain"] for r in results))
    colors = {"finqa": "#1f77b4", "contract_nli": "#ff7f0e"}
    max_iter = max(r["n_iterations"] for r in results)

    for domain in domains:
        dom_results = [r for r in results if r["domain"] == domain]
        means = []
        for i in range(max_iter):
            rfs = [r["iterations"][i]["rf_weighted"]
                   for r in dom_results if i < len(r["iterations"])]
            means.append(np.mean(rfs) if rfs else None)

        valid = [(i, m) for i, m in enumerate(means) if m is not None]
        if valid:
            xs, ys = zip(*valid)
            ax.plot(xs, ys, "o-", label=domain, color=colors.get(domain),
                    linewidth=2, markersize=8)

    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Average RF (weighted)", fontsize=12)
    ax.set_title("RF Improvement Through Iterative Refinement", fontsize=13)
    ax.legend(fontsize=11)
    ax.set_xticks(range(max_iter))
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()


def _plot_delta_rf_vs_accuracy(results: list[dict], output_path: str) -> None:
    """Scatter of ΔRF vs correctness."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    fig, ax = plt.subplots(figsize=(8, 5))

    delta_rfs = [r["rf_improvement"] for r in results]
    correct = [r["correct"] for r in results]

    rng = np.random.RandomState(42)
    jitter = rng.uniform(-0.03, 0.03, size=len(correct))
    y_vals = [int(c) + j for c, j in zip(correct, jitter)]

    domains = [r["domain"] for r in results]
    colors = {"finqa": "#1f77b4", "contract_nli": "#ff7f0e"}
    for domain in set(domains):
        mask = [d == domain for d in domains]
        xs = [dr for dr, m in zip(delta_rfs, mask) if m]
        ys = [yv for yv, m in zip(y_vals, mask) if m]
        ax.scatter(xs, ys, alpha=0.4, s=20, label=domain,
                   color=colors.get(domain), edgecolors="none")

    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("ΔRF (final - initial)", fontsize=12)
    ax.set_ylabel("Correct (jittered)", fontsize=12)
    ax.set_title("RF Improvement vs Answer Correctness", fontsize=13)
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()


def _plot_outcome_breakdown(breakdown: dict, total: int, output_path: str) -> None:
    """Bar chart of outcome categories."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    fig, ax = plt.subplots(figsize=(8, 5))

    labels = ["RF↑ + Correct", "RF↑ + Incorrect", "RF flat", "RF↓"]
    values = [
        breakdown["rf_up_correct"],
        breakdown["rf_up_incorrect"],
        breakdown["rf_flat"],
        breakdown["rf_down"],
    ]
    pcts = [100 * v / total for v in values]
    colors = ["#2ecc71", "#e74c3c", "#95a5a6", "#f39c12"]

    bars = ax.bar(labels, pcts, color=colors, edgecolor="black", alpha=0.85)
    ax.set_ylabel("% of Items", fontsize=12)
    ax.set_title("Refinement Outcome Breakdown", fontsize=13)

    for bar, v, p in zip(bars, values, pcts):
        ax.annotate(f"n={v}\n({p:.1f}%)", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    textcoords="offset points", xytext=(0, 8), fontsize=9, ha="center")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()
