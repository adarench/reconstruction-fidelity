"""RF-Targeted Transformations Experiment.

Applies controlled positive and negative alignment transformations to the
same items and measures RF + accuracy at each level. Establishes a
dose-response relationship: alignment quality → RF → accuracy.

7 conditions per item (ordered by expected alignment quality):
  N2: noise-injected context (5 distractor paragraphs)
  N1: entity-obfuscated context (generic labels)
  baseline: raw R2 context
  P1: evidence-only (R3 gold spans)
  P2: hints prepended (key values from ground truth)
  P3: prose summary prepended (state_to_prose + raw context)
  P4: full structured state (R4 JSON) — ceiling control
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

import config
from schemas import DatasetItem
from scoring import compute_fidelity, parse_answer, exact_match
from prompts import build_ce_phase2_prompt
from conditions import get_context_for_regime, get_context_label
from controls import state_to_prose
from datasets.variants import inject_noise
from llm import call_llm, call_llm_json

logger = logging.getLogger(__name__)

ALL_CONDITIONS = ["N2", "N1", "baseline", "P1", "P2", "P3", "P4"]
CONDITION_ORDER = {c: i for i, c in enumerate(ALL_CONDITIONS)}


# ---------------------------------------------------------------------------
# Context generation per condition
# ---------------------------------------------------------------------------

def _obfuscate_entities(context: str, domain: str) -> str:
    """Replace specific entity names with generic labels."""
    result = context
    if domain == "finqa":
        # Replace company-like names with generic labels
        # Common patterns: capitalized multi-word names, ticker symbols
        companies_found = []
        for match in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', result):
            name = match.group(0)
            if name not in companies_found and len(name) > 5:
                companies_found.append(name)
        for i, name in enumerate(companies_found[:5]):
            result = result.replace(name, f"Company {'ABCDE'[i]}")
    elif domain == "contract_nli":
        # Replace party names
        replacements = [
            (r'\b[Dd]isclosing [Pp]arty\b', 'Party A'),
            (r'\b[Rr]eceiving [Pp]arty\b', 'Party B'),
            (r'\b[Cc]ompany\b', 'Entity X'),
            (r'\b[Cc]ontractor\b', 'Entity Y'),
        ]
        for pattern, repl in replacements:
            result = re.sub(pattern, repl, result)
    return result


def _build_hints(item: DatasetItem) -> str:
    """Build alignment hints from ground truth (without final answer)."""
    gt = item["ground_truth"]
    domain = item["domain"]
    hints = []

    if domain == "finqa":
        operands = gt.get("operand_values", [])
        sources = gt.get("operand_sources", [])
        num_steps = gt.get("num_steps", 0)
        operators = gt.get("operators_used", [])
        if operands:
            hints.append(f"Key numeric values: {', '.join(str(v) for v in operands)}")
        if sources:
            hints.append(f"Value sources: {', '.join(str(s) for s in sources)}")
        if operators:
            hints.append(f"Operations needed: {', '.join(operators)}")
        hints.append(f"Number of reasoning steps: {num_steps}")
    elif domain == "contract_nli":
        label = gt.get("nli_label", "")
        obligation = gt.get("obligation_type", "")
        has_evidence = gt.get("has_evidence", "no")
        if obligation:
            hints.append(f"Obligation type: {obligation.replace('_', ' ')}")
        if has_evidence == "yes":
            n_spans = gt.get("num_evidence_spans", 0)
            hints.append(f"Evidence spans found: {n_spans}")
        parties = gt.get("parties_mentioned", [])
        if parties:
            hints.append(f"Parties involved: {', '.join(p.replace('_', ' ') for p in parties)}")

    return "\n".join(f"- {h}" for h in hints) if hints else ""


def build_condition_context(item: DatasetItem, condition: str) -> str:
    """Generate context for a given transformation condition."""
    domain = item["domain"]

    if condition == "N2":
        # Noise-injected: add 5 distractor paragraphs
        return inject_noise(item["context"], domain, n_paragraphs=5, seed=42)

    elif condition == "N1":
        # Entity-obfuscated
        return _obfuscate_entities(item["context"], domain)

    elif condition == "baseline":
        # Raw R2 context
        return item["context"]

    elif condition == "P1":
        # Evidence-only (R3)
        return "\n\n".join(item["gold_evidence"])

    elif condition == "P2":
        # Hints prepended to raw context
        hints = _build_hints(item)
        return (
            "Key extracted information:\n"
            f"{hints}\n\n"
            f"Full context:\n{item['context']}"
        )

    elif condition == "P3":
        # Prose summary prepended to raw context
        prose = state_to_prose(
            item["ground_truth"],
            item["schema_descriptions"],
            domain,
        )
        return (
            "Summary of task-relevant information:\n"
            f"{prose}\n\n"
            f"Full context:\n{item['context']}"
        )

    elif condition == "P4":
        # Full structured state (R4 JSON)
        return json.dumps(item["ground_truth"], indent=2)

    else:
        raise ValueError(f"Unknown condition: {condition}")


# ---------------------------------------------------------------------------
# Extraction prompt (regime-agnostic)
# ---------------------------------------------------------------------------

def _build_extraction_prompt(item: DatasetItem, context: str) -> str:
    """Build CE phase 1 prompt with arbitrary context."""
    schema_with_descs = {
        field: item["schema_descriptions"].get(field, field)
        for field in item["schema"]
    }

    parts = [
        f"Context:\n{context}",
        "",
        "Extract the following fields from the context as JSON:",
        json.dumps(schema_with_descs, indent=2),
        "",
        "For each field, extract the value from the context. "
        "Use the field descriptions as guidance for what to extract.",
    ]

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

def run_transformation_trial(
    item: DatasetItem,
    conditions: list[str] | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Run all conditions for a single item."""
    if conditions is None:
        conditions = ALL_CONDITIONS

    results_per_condition = {}

    for condition in conditions:
        try:
            # Generate context for this condition
            context = build_condition_context(item, condition)

            # CE Phase 1: extract state
            extraction_prompt = _build_extraction_prompt(item, context)
            predicted_state = call_llm_json(extraction_prompt, model=model)

            # Compute RF
            if predicted_state:
                rf_u, rf_w, f_scores, f_errors = compute_fidelity(
                    predicted_state, item["ground_truth"],
                    item["schema"], item["field_weights"], item["domain"],
                )
            else:
                rf_u, rf_w, f_scores, f_errors = 0.0, 0.0, {}, {}

            # CE Phase 2: answer from extracted state
            phase2_prompt = build_ce_phase2_prompt(item, predicted_state or {})
            raw_output = call_llm(phase2_prompt, model=model)
            predicted_answer = parse_answer(raw_output, item["answer_choices"])
            correct = _score_answer(item, predicted_answer)

            results_per_condition[condition] = {
                "rf_uniform": rf_u,
                "rf_weighted": rf_w,
                "correct": correct,
                "predicted_answer": predicted_answer,
            }

        except Exception as e:
            logger.error("Condition %s failed for %s: %s", condition, item["id"], e)
            results_per_condition[condition] = {
                "rf_uniform": 0.0,
                "rf_weighted": 0.0,
                "correct": False,
                "predicted_answer": "",
                "error": str(e),
            }

    return {
        "item_id": item["id"],
        "domain": item["domain"],
        "conditions": results_per_condition,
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


def run_transformation_experiment(
    items: list[DatasetItem],
    conditions: list[str] | None = None,
    model: str | None = None,
    output_dir: str = "results/transformations",
    dry_run: bool = False,
) -> list[dict]:
    """Run transformation experiment with checkpointing."""
    if conditions is None:
        conditions = ALL_CONDITIONS

    completed = _load_completed(output_dir)
    results = []
    total = len(items)
    done = 0

    logger.info(
        "Starting transformation experiment: %d items, %d conditions",
        total, len(conditions),
    )

    for item in items:
        if item["id"] in completed:
            done += 1
            continue

        if dry_run:
            logger.info("[DRY RUN] Would run transformations: %s", item["id"])
            done += 1
            continue

        try:
            result = run_transformation_trial(item, conditions=conditions, model=model)
            results.append(result)
            _save_result(result, output_dir)
            done += 1

            if done % 25 == 0:
                logger.info("Transformation progress: %d/%d", done, total)

        except Exception as e:
            logger.error("Failed transformations for %s: %s", item["id"], e)
            continue

    logger.info("Transformation experiment complete: %d trials", len(results))
    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze_transformation_results(
    results: list[dict] | None = None,
    output_dir: str = "results/transformations",
) -> dict[str, Any]:
    """Compute summary statistics and generate plots."""
    if results is None:
        cp = _checkpoint_path(output_dir)
        results = [json.loads(l) for l in open(cp)]

    if not results:
        return {"error": "No results"}

    import pandas as pd
    from scipy import stats

    analysis = {"n_total": len(results)}

    # Per-condition summary (overall)
    condition_rows = []
    for condition in ALL_CONDITIONS:
        rfs = [r["conditions"][condition]["rf_weighted"]
               for r in results if condition in r["conditions"]]
        accs = [r["conditions"][condition]["correct"]
                for r in results if condition in r["conditions"]]
        if rfs:
            condition_rows.append({
                "condition": condition,
                "domain": "all",
                "avg_rf": np.mean(rfs),
                "avg_accuracy": np.mean(accs),
                "n": len(rfs),
            })

    # Per-domain per-condition
    for domain in sorted(set(r["domain"] for r in results)):
        dom = [r for r in results if r["domain"] == domain]
        for condition in ALL_CONDITIONS:
            rfs = [r["conditions"][condition]["rf_weighted"]
                   for r in dom if condition in r["conditions"]]
            accs = [r["conditions"][condition]["correct"]
                    for r in dom if condition in r["conditions"]]
            if rfs:
                condition_rows.append({
                    "condition": condition,
                    "domain": domain,
                    "avg_rf": np.mean(rfs),
                    "avg_accuracy": np.mean(accs),
                    "n": len(rfs),
                })

    analysis["condition_summary"] = condition_rows

    # Monotonicity check: what % of items have RF(N2) < RF(baseline) < RF(P4)?
    monotonic = 0
    total_check = 0
    for r in results:
        c = r["conditions"]
        if "N2" in c and "baseline" in c and "P4" in c:
            total_check += 1
            if (c["N2"]["rf_weighted"] < c["baseline"]["rf_weighted"] <
                    c["P4"]["rf_weighted"]):
                monotonic += 1
    if total_check:
        analysis["monotonicity_rate"] = monotonic / total_check
        analysis["monotonicity_n"] = total_check

    # Correlation: condition rank vs RF, condition rank vs accuracy
    ranks = []
    rfs_all = []
    accs_all = []
    for r in results:
        for cond, data in r["conditions"].items():
            if cond in CONDITION_ORDER:
                ranks.append(CONDITION_ORDER[cond])
                rfs_all.append(data["rf_weighted"])
                accs_all.append(int(data["correct"]))

    if ranks:
        r_rf, p_rf = stats.spearmanr(ranks, rfs_all)
        r_acc, p_acc = stats.spearmanr(ranks, accs_all)
        analysis["rank_rf_spearman"] = {"r": r_rf, "p": p_rf}
        analysis["rank_accuracy_spearman"] = {"r": r_acc, "p": p_acc}

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(condition_rows).to_csv(out / "transformation_summary.csv", index=False)

    with open(out / "transformation_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    # Plots
    _plot_alignment_gradient(condition_rows, str(out / "alignment_gradient.png"))

    logger.info("Transformation analysis saved to %s", out)
    return analysis


def _plot_alignment_gradient(rows: list[dict], output_path: str) -> None:
    """Line plot: x = condition, y = RF and accuracy, per domain."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    import pandas as pd
    df = pd.DataFrame(rows)

    domains = [d for d in df["domain"].unique() if d != "all"]
    fig, axes = plt.subplots(1, len(domains), figsize=(7 * len(domains), 5), sharey=True)
    if len(domains) == 1:
        axes = [axes]

    condition_labels = {
        "N2": "N2\n(noise)",
        "N1": "N1\n(obfusc.)",
        "baseline": "Base\n(R2)",
        "P1": "P1\n(evidence)",
        "P2": "P2\n(hints)",
        "P3": "P3\n(prose)",
        "P4": "P4\n(JSON)",
    }

    for ax, domain in zip(axes, sorted(domains)):
        dom_df = df[(df["domain"] == domain)]
        # Sort by condition order
        dom_df = dom_df.copy()
        dom_df["order"] = dom_df["condition"].map(CONDITION_ORDER)
        dom_df = dom_df.sort_values("order")

        if dom_df.empty:
            continue

        x = range(len(dom_df))
        labels = [condition_labels.get(c, c) for c in dom_df["condition"]]

        ax.plot(x, dom_df["avg_rf"], "o-", color="#1f77b4", linewidth=2,
                markersize=7, label="Avg RF")
        ax.plot(x, dom_df["avg_accuracy"], "s--", color="#e74c3c", linewidth=2,
                markersize=7, label="Accuracy")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(domain, fontsize=13)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)
        ax.axvline(x=2, color="gray", linestyle=":", alpha=0.4)  # baseline marker

    axes[0].set_ylabel("Score", fontsize=12)
    fig.suptitle("Alignment Gradient: RF and Accuracy by Transformation", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved plot to %s", output_path)
    plt.close()
