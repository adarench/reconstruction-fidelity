"""Experiment orchestrator.

Iterates over (dataset x regime x prompting), calls the LLM, scores
results, and saves checkpoints.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import config
from schemas import DatasetItem, TrialResult
from scoring import compute_fidelity, exact_match, parse_answer
from conditions import is_valid_combination
from prompts import build_prompt, build_ce_phase2_prompt, build_extraction_probe_prompt
from llm import call_llm, call_llm_json

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single trial execution
# ---------------------------------------------------------------------------

def run_trial(
    item: DatasetItem,
    regime: str,
    prompting: str,
    model: str | None = None,
    measure_rf_probe: bool = False,
) -> TrialResult:
    """Execute a single (item, regime, prompting) trial.

    Args:
        item: The dataset item.
        regime: Experimental regime (R1-R5, FC_NL).
        prompting: Prompting baseline (vanilla, cot, ce, retrieval).
        model: Optional model override.
        measure_rf_probe: If True, run extraction probe for non-CE conditions.

    Returns:
        A TrialResult with scores.
    """
    predicted_state = None
    raw_output = ""

    if prompting == "ce":
        # Two-phase: extract then answer
        phase1_prompt = build_prompt(item, regime, "ce")
        predicted_state = call_llm_json(phase1_prompt, model=model)
        raw_phase1 = json.dumps(predicted_state)

        phase2_prompt = build_ce_phase2_prompt(item, predicted_state)
        raw_output = call_llm(phase2_prompt, model=model)
    else:
        prompt = build_prompt(item, regime, prompting)
        raw_output = call_llm(prompt, model=model)

        # Optional: extraction probe for RF measurement
        if measure_rf_probe:
            probe_prompt = build_extraction_probe_prompt(item, raw_output)
            predicted_state = call_llm_json(probe_prompt, model=model)

    # Score reconstruction fidelity
    fidelity = None
    fidelity_weighted = None
    field_scores = None
    field_errors = None

    if predicted_state:
        fidelity, fidelity_weighted, field_scores, field_errors = compute_fidelity(
            predicted_state=predicted_state,
            ground_truth=item["ground_truth"],
            schema=item["schema"],
            field_weights=item["field_weights"],
            domain=item["domain"],
        )

    # Score answer accuracy
    predicted_answer = parse_answer(raw_output, item["answer_choices"])

    # For numeric answers (FinQA), use tolerance-based matching
    # Handle percentage confusion: 0.935 vs 93.5% both valid
    if item["domain"] == "finqa":
        try:
            pred_str = predicted_answer.replace(",", "").replace("%", "").replace("$", "").strip()
            pred_num = float(pred_str)
            gold_num = float(item["answer"])
            tol = config.NUMERIC_TOLERANCES.get(("finqa", "final_answer"), 0.005)
            # Direct match
            correct = abs(pred_num - gold_num) <= tol
            # Try percentage conversion: pred might be 93.5 when gold is 0.935
            if not correct and abs(gold_num) < 1:
                correct = abs(pred_num / 100 - gold_num) <= tol
            # Or reverse: pred might be 0.935 when gold is 93.5
            if not correct and abs(gold_num) > 1:
                correct = abs(pred_num * 100 - gold_num) <= tol
        except (ValueError, TypeError):
            correct = exact_match(predicted_answer, item["answer"])
    else:
        correct = exact_match(predicted_answer, item["answer"])

    return TrialResult(
        item_id=item["id"],
        regime=regime,
        prompting=prompting,
        predicted_state=predicted_state,
        fidelity=fidelity,
        fidelity_weighted=fidelity_weighted,
        field_scores=field_scores,
        field_errors=field_errors,
        predicted_answer=predicted_answer,
        correct=correct,
        raw_llm_output=raw_output,
    )


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def _checkpoint_path(output_dir: str) -> Path:
    return Path(output_dir) / "checkpoint.jsonl"


def _load_completed(output_dir: str) -> set[str]:
    """Load set of completed trial keys from checkpoint."""
    cp = _checkpoint_path(output_dir)
    completed = set()
    if cp.exists():
        with open(cp, "r") as f:
            for line in f:
                try:
                    trial = json.loads(line)
                    key = f"{trial['item_id']}|{trial['regime']}|{trial['prompting']}"
                    completed.add(key)
                except (json.JSONDecodeError, KeyError):
                    continue
    return completed


def _save_trial(trial: TrialResult, output_dir: str) -> None:
    """Append a trial result to the checkpoint file."""
    cp = _checkpoint_path(output_dir)
    cp.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(trial)
    # Remove non-serializable fields or truncate
    if serializable.get("raw_llm_output") and len(serializable["raw_llm_output"]) > 5000:
        serializable["raw_llm_output"] = serializable["raw_llm_output"][:5000] + "..."
    with open(cp, "a") as f:
        f.write(json.dumps(serializable, default=str) + "\n")


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    items: list[DatasetItem],
    regimes: list[str] | None = None,
    promptings: list[str] | None = None,
    model: str | None = None,
    output_dir: str | None = None,
    measure_rf_probe: bool = False,
    dry_run: bool = False,
) -> list[TrialResult]:
    """Run the full experimental matrix.

    Args:
        items: List of DatasetItems to evaluate.
        regimes: Regimes to test. Defaults to all.
        promptings: Prompting baselines. Defaults to all.
        model: Optional model override.
        output_dir: Directory for checkpoints and results.
        measure_rf_probe: Run extraction probes for RF on non-CE conditions.
        dry_run: If True, just log what would be run without calling LLM.
    """
    if regimes is None:
        regimes = config.REGIMES
    if promptings is None:
        promptings = config.PROMPTING_BASELINES
    if output_dir is None:
        output_dir = config.OUTPUT_DIR

    completed = _load_completed(output_dir)
    results: list[TrialResult] = []

    total_cells = sum(
        1 for item in items
        for r in regimes
        for p in promptings
        if is_valid_combination(r, p)
    )
    done = 0

    logger.info(
        "Starting experiment: %d items x %d regimes x %d promptings = %d valid cells (%d already completed)",
        len(items), len(regimes), len(promptings), total_cells, len(completed),
    )

    for item in items:
        for regime in regimes:
            for prompting in promptings:
                if not is_valid_combination(regime, prompting):
                    continue

                trial_key = f"{item['id']}|{regime}|{prompting}"
                if trial_key in completed:
                    done += 1
                    continue

                if dry_run:
                    logger.info("[DRY RUN] Would run: %s", trial_key)
                    done += 1
                    continue

                try:
                    trial = run_trial(
                        item, regime, prompting,
                        model=model,
                        measure_rf_probe=measure_rf_probe,
                    )
                    results.append(trial)
                    _save_trial(trial, output_dir)
                    done += 1

                    if done % 50 == 0:
                        logger.info("Progress: %d/%d trials completed", done, total_cells)

                except Exception as e:
                    logger.error("Failed trial %s: %s", trial_key, e)
                    continue

    logger.info("Experiment complete: %d trials executed, %d total", len(results), done)
    return results


# ---------------------------------------------------------------------------
# Ablation experiment runner
# ---------------------------------------------------------------------------

def run_ablation_experiment(
    items: list[DatasetItem],
    base_regimes: list[str] | None = None,
    ablation_levels: list[str] | None = None,
    prompting: str = "vanilla",
    model: str | None = None,
    output_dir: str = "results/ablation",
    seed: int = 42,
    dry_run: bool = False,
) -> list[TrialResult]:
    """Run ablation experiment: degrade alignment quality and measure accuracy.

    For each (item, regime, ablation_level), generates an ablated context
    and runs a trial. Results are checkpointed separately from the main experiment.
    """
    from ablations import generate_ablated_context, ABLATION_LEVELS
    from conditions import get_context_for_regime

    if base_regimes is None:
        base_regimes = ["R4", "R5", "FC_NL"]
    if ablation_levels is None:
        ablation_levels = ABLATION_LEVELS

    completed = _load_completed(output_dir)
    results: list[TrialResult] = []

    total = len(items) * len(base_regimes) * len(ablation_levels)
    done = 0

    logger.info(
        "Starting ablation experiment: %d items x %d regimes x %d levels = %d trials",
        len(items), len(base_regimes), len(ablation_levels), total,
    )

    for item in items:
        for regime in base_regimes:
            for level in ablation_levels:
                trial_id = f"{item['id']}_{level}"
                trial_key = f"{trial_id}|{regime}|{prompting}"

                if trial_key in completed:
                    done += 1
                    continue

                if dry_run:
                    logger.info("[DRY RUN] Would run ablation: %s", trial_key)
                    done += 1
                    continue

                try:
                    # Generate ablated context
                    ablated_context = generate_ablated_context(
                        item, regime, level,
                        seed=seed + hash(item["id"]) % 10000,
                    )

                    # Build prompt with ablated context injected
                    from prompts import build_vanilla_prompt, build_cot_prompt
                    from conditions import get_context_label
                    import copy

                    # Create a temporary item with ablated context
                    temp_item = copy.deepcopy(item)
                    temp_item["id"] = trial_id

                    if regime == "R4":
                        temp_item["_ablated_context"] = ablated_context
                    elif regime == "R5":
                        temp_item["token_matched_context"] = ablated_context
                    elif regime == "FC_NL":
                        temp_item["format_control_nl"] = ablated_context

                    # Build prompt manually with the ablated context
                    label = get_context_label(regime)
                    question = temp_item["question"]
                    choices = temp_item["answer_choices"]

                    # Use the ablated context directly
                    if regime == "R4":
                        context = ablated_context
                    elif regime == "R5":
                        context = temp_item["token_matched_context"]
                    else:
                        context = temp_item["format_control_nl"]

                    parts = [f"{label}:\n{context}", ""]
                    parts.append(f"Question: {question}")
                    if len(choices) > 1 and not all(c == choices[0] for c in choices):
                        choices_str = "\n".join(
                            f"  {chr(65+i)}) {c}" for i, c in enumerate(choices)
                        )
                        parts.append(f"\nAnswer choices:\n{choices_str}")
                    parts.append(f"\nBased on the {label.lower()} above, provide your answer.")

                    if prompting == "cot":
                        parts.append(
                            "\nThink step by step before answering. Show your reasoning, "
                            "then provide your final answer on the last line prefixed with 'ANSWER: '."
                        )
                    else:
                        parts.append("\nProvide only your final answer, nothing else.")

                    prompt = "\n".join(parts)
                    raw_output = call_llm(prompt, model=model)

                    # Score answer
                    predicted_answer = parse_answer(raw_output, item["answer_choices"])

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

                    trial = TrialResult(
                        item_id=trial_id,
                        regime=regime,
                        prompting=prompting,
                        predicted_state=None,
                        fidelity=None,
                        fidelity_weighted=None,
                        field_scores=None,
                        field_errors=None,
                        predicted_answer=predicted_answer,
                        correct=correct,
                        raw_llm_output=raw_output,
                    )

                    results.append(trial)
                    _save_trial(trial, output_dir)
                    done += 1

                    if done % 50 == 0:
                        logger.info("Ablation progress: %d/%d", done, total)

                except Exception as e:
                    logger.error("Failed ablation trial %s: %s", trial_key, e)
                    continue

    logger.info("Ablation experiment complete: %d trials executed", len(results))
    return results


# ---------------------------------------------------------------------------
# Perturbation experiment runner
# ---------------------------------------------------------------------------

def run_perturbation_experiment(
    items: list[DatasetItem],
    base_regimes: list[str] | None = None,
    prompting: str = "vanilla",
    k_perturbations: int = 5,
    model: str | None = None,
    output_dir: str = "results/perturbation",
    seed: int = 42,
    dry_run: bool = False,
) -> list[TrialResult]:
    """Run perturbation stability experiment.

    For each (item, regime), generates k perturbation variants and runs each.
    Measures answer stability across perturbations.
    """
    from perturbations import generate_perturbations

    if base_regimes is None:
        base_regimes = ["R4", "R5", "FC_NL"]

    completed = _load_completed(output_dir)
    results: list[TrialResult] = []

    total = len(items) * len(base_regimes) * k_perturbations
    done = 0

    logger.info(
        "Starting perturbation experiment: %d items x %d regimes x %d perturbations = %d trials",
        len(items), len(base_regimes), k_perturbations, total,
    )

    for item in items:
        for regime in base_regimes:
            perturbations = generate_perturbations(
                item, regime, k=k_perturbations, seed=seed,
            )

            for perturb_id, perturbed_context, perturb_type in perturbations:
                trial_id = f"{item['id']}_{perturb_id}"
                trial_key = f"{trial_id}|{regime}|{prompting}"

                if trial_key in completed:
                    done += 1
                    continue

                if dry_run:
                    logger.info("[DRY RUN] Would run perturbation: %s", trial_key)
                    done += 1
                    continue

                try:
                    from conditions import get_context_label

                    label = get_context_label(regime)
                    question = item["question"]
                    choices = item["answer_choices"]

                    parts = [f"{label}:\n{perturbed_context}", ""]
                    parts.append(f"Question: {question}")
                    if len(choices) > 1 and not all(c == choices[0] for c in choices):
                        choices_str = "\n".join(
                            f"  {chr(65+i)}) {c}" for i, c in enumerate(choices)
                        )
                        parts.append(f"\nAnswer choices:\n{choices_str}")
                    parts.append(f"\nBased on the {label.lower()} above, provide your answer.")

                    if prompting == "cot":
                        parts.append(
                            "\nThink step by step before answering. Show your reasoning, "
                            "then provide your final answer on the last line prefixed with 'ANSWER: '."
                        )
                    else:
                        parts.append("\nProvide only your final answer, nothing else.")

                    prompt = "\n".join(parts)
                    raw_output = call_llm(prompt, model=model)

                    predicted_answer = parse_answer(raw_output, item["answer_choices"])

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

                    trial = TrialResult(
                        item_id=trial_id,
                        regime=regime,
                        prompting=prompting,
                        predicted_state=None,
                        fidelity=None,
                        fidelity_weighted=None,
                        field_scores=None,
                        field_errors=None,
                        predicted_answer=predicted_answer,
                        correct=correct,
                        raw_llm_output=raw_output,
                    )

                    results.append(trial)
                    _save_trial(trial, output_dir)
                    done += 1

                    if done % 50 == 0:
                        logger.info("Perturbation progress: %d/%d", done, total)

                except Exception as e:
                    logger.error("Failed perturbation trial %s: %s", trial_key, e)
                    continue

    logger.info("Perturbation experiment complete: %d trials executed", len(results))
    return results


# ---------------------------------------------------------------------------
# Results loading
# ---------------------------------------------------------------------------

def load_results(output_dir: str | None = None) -> list[TrialResult]:
    """Load all trial results from checkpoint file."""
    if output_dir is None:
        output_dir = config.OUTPUT_DIR

    cp = _checkpoint_path(output_dir)
    if not cp.exists():
        return []

    results = []
    with open(cp, "r") as f:
        for line in f:
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return results
