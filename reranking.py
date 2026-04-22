"""RF-Based Reranking Experiment.

Generates multiple candidate state representations, scores each with RF,
and selects the highest-RF candidate. Tests whether RF is a useful
selection signal, not just a diagnostic.

Strategies compared:
  - first: use the first candidate (single-shot baseline)
  - random: randomly pick one of K candidates
  - max_rf: select candidate with highest RF (key method)
"""

from __future__ import annotations

import json
import logging
import random as rand_module
from pathlib import Path
from typing import Any

import numpy as np

import config
from schemas import DatasetItem
from scoring import compute_fidelity, parse_answer, exact_match
from prompts import build_ce_phase1_prompt, build_ce_phase2_prompt
from conditions import get_context_for_regime, get_context_label
from llm import call_llm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# JSON parsing (decoupled from LLM call for temperature control)
# ---------------------------------------------------------------------------

def _parse_json_from_text(raw: str) -> dict[str, Any]:
    """Extract JSON from LLM response text. Same logic as call_llm_json."""
    text = raw.strip()

    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        json_lines = []
        in_fence = False
        for line in lines:
            if line.strip().startswith("```") and not in_fence:
                in_fence = True
                continue
            if line.strip() == "```" and in_fence:
                break
            if in_fence:
                json_lines.append(line)
        text = "\n".join(json_lines)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
        return {}


# ---------------------------------------------------------------------------
# Prompt variants for diversity
# ---------------------------------------------------------------------------

def _build_variant_a_prompt(item: DatasetItem, regime: str) -> str:
    """Field-first variant: shows question before schema to prime extraction."""
    context = get_context_for_regime(item, regime)
    label = get_context_label(regime)

    schema_with_descs = {
        field: item["schema_descriptions"].get(field, field)
        for field in item["schema"]
    }

    parts = []
    if context is not None:
        parts.append(f"{label}:\n{context}")
        parts.append("")

    parts.append(f"For the following question, identify the key quantities and relationships in the context:")
    parts.append(f"Question: {item['question']}")
    parts.append("")
    parts.append("Now extract these fields as JSON:")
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


def _build_variant_b_prompt(item: DatasetItem, regime: str) -> str:
    """Step-by-step variant: encourages careful per-field extraction."""
    context = get_context_for_regime(item, regime)
    label = get_context_label(regime)

    schema_with_descs = {
        field: item["schema_descriptions"].get(field, field)
        for field in item["schema"]
    }

    parts = []
    if context is not None:
        parts.append(f"{label}:\n{context}")
        parts.append("")

    parts.append("Carefully read the context above. Then extract each of the following fields one at a time.")
    parts.append("")
    parts.append("Fields to extract:")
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
    parts.append("\nThink about each field carefully before writing your JSON response.")
    parts.append("Respond with ONLY valid JSON. No explanation or additional text.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def generate_candidates(
    item: DatasetItem,
    regime: str = "R2",
    k: int = 5,
    temperature: float = 0.7,
    model: str | None = None,
) -> list[dict[str, Any]]:
    """Generate k candidate state representations with diversity.

    Candidates 0..(k-2): temperature sampling with standard CE prompt
    Candidate k-1: prompt variant A (deterministic)
    Candidate k (if k>=5): prompt variant B (deterministic)
    """
    candidates = []
    base_prompt = build_ce_phase1_prompt(item, regime)

    # Temperature-sampled candidates
    n_temp = max(1, k - 2)
    for i in range(n_temp):
        try:
            raw = call_llm(base_prompt, model=model, temperature=temperature)
            state = _parse_json_from_text(raw)
            if state:
                rf_u, rf_w, f_scores, f_errors = compute_fidelity(
                    state, item["ground_truth"], item["schema"],
                    item["field_weights"], item["domain"],
                )
                candidates.append({
                    "source": f"temp_sample_{i}",
                    "state": state,
                    "rf_uniform": rf_u,
                    "rf_weighted": rf_w,
                    "field_scores": f_scores,
                    "field_errors": f_errors,
                })
        except Exception as e:
            logger.warning("Candidate temp_sample_%d failed: %s", i, e)

    # Prompt variant A (deterministic)
    try:
        prompt_a = _build_variant_a_prompt(item, regime)
        raw_a = call_llm(prompt_a, model=model, temperature=0.0)
        state_a = _parse_json_from_text(raw_a)
        if state_a:
            rf_u, rf_w, f_scores, f_errors = compute_fidelity(
                state_a, item["ground_truth"], item["schema"],
                item["field_weights"], item["domain"],
            )
            candidates.append({
                "source": "variant_a",
                "state": state_a,
                "rf_uniform": rf_u,
                "rf_weighted": rf_w,
                "field_scores": f_scores,
                "field_errors": f_errors,
            })
    except Exception as e:
        logger.warning("Candidate variant_a failed: %s", e)

    # Prompt variant B (deterministic)
    if k >= 5:
        try:
            prompt_b = _build_variant_b_prompt(item, regime)
            raw_b = call_llm(prompt_b, model=model, temperature=0.0)
            state_b = _parse_json_from_text(raw_b)
            if state_b:
                rf_u, rf_w, f_scores, f_errors = compute_fidelity(
                    state_b, item["ground_truth"], item["schema"],
                    item["field_weights"], item["domain"],
                )
                candidates.append({
                    "source": "variant_b",
                    "state": state_b,
                    "rf_uniform": rf_u,
                    "rf_weighted": rf_w,
                    "field_scores": f_scores,
                    "field_errors": f_errors,
                })
        except Exception as e:
            logger.warning("Candidate variant_b failed: %s", e)

    return candidates


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def select_candidate(
    candidates: list[dict],
    strategy: str,
    seed: int = 42,
) -> dict | None:
    """Select a candidate using the given strategy."""
    if not candidates:
        return None

    if strategy == "first":
        return candidates[0]
    elif strategy == "random":
        rng = rand_module.Random(seed)
        return rng.choice(candidates)
    elif strategy == "max_rf":
        return max(candidates, key=lambda c: c["rf_weighted"])
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# ---------------------------------------------------------------------------
# Answer scoring (reused from runner.py)
# ---------------------------------------------------------------------------

def _score_answer(item: DatasetItem, predicted_answer: str) -> bool:
    """Score answer correctness, matching runner.py logic exactly."""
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

def run_reranking_trial(
    item: DatasetItem,
    regime: str = "R2",
    k: int = 5,
    temperature: float = 0.7,
    model: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full reranking trial: generate candidates, select per strategy, answer."""
    candidates = generate_candidates(item, regime, k, temperature, model)

    if len(candidates) < 2:
        logger.warning("Only %d valid candidates for %s, need ≥2", len(candidates), item["id"])
        if not candidates:
            return {
                "item_id": item["id"],
                "domain": item["domain"],
                "regime": regime,
                "n_candidates": 0,
                "candidates": [],
                "strategies": {},
                "error": "no valid candidates",
            }

    strategies = {}
    # Cache answers: if two strategies select the same candidate, reuse answer
    answer_cache: dict[int, tuple[str, bool]] = {}

    for strategy in ["first", "random", "max_rf"]:
        selected = select_candidate(candidates, strategy, seed=seed)
        if selected is None:
            continue

        # Find candidate index for caching
        cand_idx = candidates.index(selected)

        if cand_idx in answer_cache:
            predicted_answer, correct = answer_cache[cand_idx]
        else:
            phase2_prompt = build_ce_phase2_prompt(item, selected["state"])
            raw_output = call_llm(phase2_prompt, model=model)
            predicted_answer = parse_answer(raw_output, item["answer_choices"])
            correct = _score_answer(item, predicted_answer)
            answer_cache[cand_idx] = (predicted_answer, correct)

        strategies[strategy] = {
            "rf_weighted": selected["rf_weighted"],
            "rf_uniform": selected["rf_uniform"],
            "source": selected["source"],
            "predicted_answer": predicted_answer,
            "correct": correct,
        }

    return {
        "item_id": item["id"],
        "domain": item["domain"],
        "regime": regime,
        "n_candidates": len(candidates),
        "candidates": [
            {"source": c["source"], "rf_weighted": c["rf_weighted"], "rf_uniform": c["rf_uniform"]}
            for c in candidates
        ],
        "rf_variance": float(np.var([c["rf_weighted"] for c in candidates])) if candidates else 0.0,
        "strategies": strategies,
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


def run_reranking_experiment(
    items: list[DatasetItem],
    regime: str = "R2",
    k: int = 5,
    temperature: float = 0.7,
    model: str | None = None,
    output_dir: str = "results/reranking",
    dry_run: bool = False,
    seed: int = 42,
) -> list[dict]:
    """Run reranking experiment with checkpointing."""
    completed = _load_completed(output_dir)
    results = []
    total = len(items)
    done = 0

    logger.info(
        "Starting reranking experiment: %d items, regime=%s, k=%d, temp=%.1f",
        total, regime, k, temperature,
    )

    for item in items:
        if item["id"] in completed:
            done += 1
            continue

        if dry_run:
            logger.info("[DRY RUN] Would run reranking: %s", item["id"])
            done += 1
            continue

        try:
            result = run_reranking_trial(
                item, regime=regime, k=k, temperature=temperature,
                model=model, seed=seed,
            )
            results.append(result)
            _save_result(result, output_dir)
            done += 1

            if done % 25 == 0:
                logger.info("Reranking progress: %d/%d", done, total)

        except Exception as e:
            logger.error("Failed reranking for %s: %s", item["id"], e)
            continue

    logger.info("Reranking experiment complete: %d trials", len(results))
    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_reranking_results(
    results: list[dict] | None = None,
    output_dir: str = "results/reranking",
) -> dict[str, Any]:
    """Compute summary statistics and generate plots."""
    if results is None:
        cp = _checkpoint_path(output_dir)
        results = [json.loads(l) for l in open(cp)]

    if not results:
        return {"error": "No results"}

    import pandas as pd

    # Filter to items with valid strategies
    valid = [r for r in results if r.get("strategies") and "first" in r["strategies"]]
    analysis = {"n_total": len(results), "n_valid": len(valid)}

    # Per-strategy summary
    for strategy in ["first", "random", "max_rf"]:
        rfs = [r["strategies"][strategy]["rf_weighted"] for r in valid if strategy in r["strategies"]]
        accs = [r["strategies"][strategy]["correct"] for r in valid if strategy in r["strategies"]]
        if rfs:
            analysis[f"{strategy}_avg_rf"] = float(np.mean(rfs))
            analysis[f"{strategy}_accuracy"] = float(np.mean(accs))
            analysis[f"{strategy}_n"] = len(rfs)

    # Per-domain breakdown
    for domain in set(r["domain"] for r in valid):
        dom = [r for r in valid if r["domain"] == domain]
        for strategy in ["first", "random", "max_rf"]:
            accs = [r["strategies"][strategy]["correct"] for r in dom if strategy in r["strategies"]]
            rfs = [r["strategies"][strategy]["rf_weighted"] for r in dom if strategy in r["strategies"]]
            if accs:
                analysis[f"{domain}_{strategy}_accuracy"] = float(np.mean(accs))
                analysis[f"{domain}_{strategy}_avg_rf"] = float(np.mean(rfs))
                analysis[f"{domain}_{strategy}_n"] = len(accs)

    # Win rate: max_rf beats first
    wins = sum(
        1 for r in valid
        if r["strategies"].get("max_rf", {}).get("correct", False)
        and not r["strategies"].get("first", {}).get("correct", True)
    )
    losses = sum(
        1 for r in valid
        if not r["strategies"].get("max_rf", {}).get("correct", True)
        and r["strategies"].get("first", {}).get("correct", False)
    )
    analysis["max_rf_wins_over_first"] = wins
    analysis["max_rf_losses_to_first"] = losses
    analysis["net_wins"] = wins - losses

    # Candidate diversity
    rf_variances = [r["rf_variance"] for r in valid]
    analysis["avg_candidate_rf_variance"] = float(np.mean(rf_variances))
    analysis["pct_items_with_rf_diversity"] = float(np.mean([v > 0.001 for v in rf_variances]))

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Summary table
    summary_rows = []
    for domain in sorted(set(r["domain"] for r in valid)):
        for strategy in ["first", "random", "max_rf"]:
            key_acc = f"{domain}_{strategy}_accuracy"
            key_rf = f"{domain}_{strategy}_avg_rf"
            key_n = f"{domain}_{strategy}_n"
            if key_acc in analysis:
                summary_rows.append({
                    "domain": domain,
                    "strategy": strategy,
                    "accuracy": analysis[key_acc],
                    "avg_rf": analysis[key_rf],
                    "n": analysis[key_n],
                })
    pd.DataFrame(summary_rows).to_csv(out / "reranking_summary.csv", index=False)

    with open(out / "reranking_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Plots
    _plot_strategy_comparison(summary_rows, str(out / "reranking_comparison.png"))
    _plot_rf_distribution(valid, str(out / "rf_distribution.png"))

    logger.info("Reranking analysis saved to %s", out)
    return analysis


def _plot_strategy_comparison(summary_rows: list[dict], output_path: str) -> None:
    """Grouped bar chart: accuracy by strategy, faceted by domain."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    if not summary_rows:
        return

    df = __import__("pandas").DataFrame(summary_rows)
    domains = sorted(df["domain"].unique())

    fig, axes = plt.subplots(1, len(domains), figsize=(6 * len(domains), 5), sharey=True)
    if len(domains) == 1:
        axes = [axes]

    colors = {"first": "#95a5a6", "random": "#f39c12", "max_rf": "#2ecc71"}
    strategy_labels = {"first": "Single-shot", "random": "Random", "max_rf": "RF-selected"}

    for ax, domain in zip(axes, domains):
        dom_df = df[df["domain"] == domain]
        strategies = dom_df["strategy"].tolist()
        accs = dom_df["accuracy"].tolist()

        x = range(len(strategies))
        bars = ax.bar(x, accs, color=[colors[s] for s in strategies], edgecolor="black", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([strategy_labels[s] for s in strategies], fontsize=10)
        ax.set_title(domain, fontsize=13)
        ax.set_ylim(0, 1.05)

        for bar, acc, row in zip(bars, accs, dom_df.itertuples()):
            ax.annotate(f"{acc:.1%}\nn={row.n}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 8),
                        fontsize=9, ha="center")

    axes[0].set_ylabel("Accuracy", fontsize=12)
    fig.suptitle("Accuracy by Selection Strategy", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()


def _plot_rf_distribution(results: list[dict], output_path: str) -> None:
    """Histogram of candidate RF scores across all items."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    all_rfs = []
    for r in results:
        for c in r.get("candidates", []):
            all_rfs.append(c["rf_weighted"])

    if not all_rfs:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(all_rfs, bins=20, color="#3498db", edgecolor="black", alpha=0.8)
    ax.set_xlabel("RF (weighted)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"Distribution of Candidate RF Scores (n={len(all_rfs)})", fontsize=13)
    ax.axvline(x=np.mean(all_rfs), color="red", linestyle="--", label=f"Mean={np.mean(all_rfs):.3f}")
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()
