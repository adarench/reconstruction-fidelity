"""Prompt perturbation generators for stability analysis.

Five perturbation types per regime that preserve all semantic content
but modify surface form. All perturbations are deterministic (seeded)
and template-based (no LLM calls).

JSON perturbations (R4):
  P1: field reorder
  P2: compact formatting
  P3: key renaming (cosmetic synonyms)
  P4: value format variation
  P5: comment/metadata injection

NL perturbations (R5, FC_NL):
  P1: sentence reorder
  P2: discourse marker swap
  P3: verbosity shift (expand)
  P4: verbosity shift (compress)
  P5: passive/active voice flip
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from schemas import DatasetItem
from conditions import get_context_for_regime


# ---------------------------------------------------------------------------
# JSON perturbations (R4)
# ---------------------------------------------------------------------------

def perturb_json_field_reorder(gt: dict[str, Any], seed: int = 42) -> str:
    """P1: Shuffle JSON key order (different from ablation A1 by using different seed offset)."""
    rng = random.Random(seed + 1000)
    keys = list(gt.keys())
    rng.shuffle(keys)
    return json.dumps({k: gt[k] for k in keys}, indent=2)


def perturb_json_compact(gt: dict[str, Any], seed: int = 42) -> str:
    """P2: Compact JSON formatting (no indentation, minimal whitespace)."""
    return json.dumps(gt, separators=(",", ":"))


def perturb_json_key_rename(gt: dict[str, Any], seed: int = 42) -> str:
    """P3: Rename keys to cosmetic synonyms (preserves semantics)."""
    _SYNONYMS = {
        # FinQA
        "final_answer": "computed_result",
        "operand_values": "input_numbers",
        "operand_sources": "value_origins",
        "operators_used": "operations_applied",
        "num_steps": "step_count",
        "gold_support_keys": "evidence_keys",
        "step_0_operator": "step_0_operation",
        "step_0_result": "step_0_output",
        "step_1_operator": "step_1_operation",
        "step_1_result": "step_1_output",
        "step_2_operator": "step_2_operation",
        "step_2_result": "step_2_output",
        # ContractNLI
        "nli_label": "classification",
        "has_evidence": "evidence_present",
        "num_evidence_spans": "evidence_count",
        "evidence_span_indices": "span_positions",
        "evidence_texts": "supporting_passages",
        "obligation_type": "duty_category",
        "parties_mentioned": "entities_referenced",
        "temporal_constraint": "time_limitation",
        "has_exception": "exception_exists",
    }
    renamed = {}
    for k, v in gt.items():
        new_key = _SYNONYMS.get(k, k)
        renamed[new_key] = v
    return json.dumps(renamed, indent=2)


def perturb_json_value_format(gt: dict[str, Any], seed: int = 42) -> str:
    """P4: Change value formatting (e.g., 0.4 -> 0.40, inline lists)."""
    result = {}
    for k, v in gt.items():
        if isinstance(v, float):
            # Add trailing zero
            result[k] = f"{v:.4f}" if abs(v) < 100 else str(v)
        elif isinstance(v, list) and all(isinstance(x, str) for x in v):
            # Join as comma-separated string
            result[k] = ", ".join(v)
        else:
            result[k] = v
    return json.dumps(result, indent=2)


def perturb_json_comment(gt: dict[str, Any], seed: int = 42) -> str:
    """P5: Inject neutral metadata keys alongside real data."""
    result = {"_format": "structured_state", "_version": "1.0"}
    for k, v in gt.items():
        result[k] = v
    result["_timestamp"] = "2024-01-01T00:00:00Z"
    result["_source"] = "extraction_pipeline"
    return json.dumps(result, indent=2)


# ---------------------------------------------------------------------------
# NL perturbations (R5, FC_NL)
# ---------------------------------------------------------------------------

_DISCOURSE_SWAPS = [
    ("Furthermore, it should be noted that ", "Also, "),
    ("Additionally, ", "Moreover, "),
    ("In this context, ", "Here, "),
    ("Moreover, ", "In addition, "),
    ("The relevant numeric values extracted from the context are", "The key numbers identified are"),
    ("These values were found at the following source locations", "Their sources are"),
    ("The reasoning involves", "This requires"),
    ("The final answer is", "The result is"),
    ("The supporting facts come from", "Evidence is drawn from"),
    ("The NLI classification for this hypothesis is", "This hypothesis is classified as"),
    ("The hypothesis concerns a", "This relates to a"),
    ("The parties referenced are", "Referenced parties include"),
    ("The temporal constraint is", "The time constraint is"),
    ("An exception clause is present", "An exception applies"),
    ("An exception clause is not present", "No exception applies"),
    ("There are", "We find"),
    ("evidence span(s) supporting this classification", "supporting evidence span(s)"),
]

_EXPANSION_PHRASES = [
    ("The key numbers identified are", "Upon careful examination of the data, the key numbers identified are"),
    ("Their sources are", "Tracing these values back to their origins, their sources are"),
    ("This requires", "In order to arrive at the answer, this requires"),
    ("The result is", "After completing all computation steps, the result is"),
    ("Evidence is drawn from", "The evidentiary basis for this conclusion is drawn from"),
]

_COMPRESSION_MAP = [
    ("The relevant numeric values extracted from the context are:", "Values:"),
    ("These values were found at the following source locations:", "Sources:"),
    ("The reasoning involves", "Uses"),
    ("step(s) using the operations:", "step(s):"),
    ("In step ", "Step "),
    (", the ", " "),
    (" operation yields ", "→"),
    ("The final answer is ", "Answer: "),
    ("The supporting facts come from:", "Support:"),
    ("The NLI classification for this hypothesis is ", "Label: "),
    ("The hypothesis concerns a ", "Type: "),
    ("The parties referenced are:", "Parties:"),
    ("The temporal constraint is ", "Temporal: "),
    ("An exception clause is present.", "Exception: yes."),
    ("An exception clause is not present.", "Exception: no."),
]


def perturb_nl_sentence_reorder(prose: str, seed: int = 42) -> str:
    """P1: Shuffle sentence order (different seed from ablation)."""
    rng = random.Random(seed + 2000)
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', prose) if s.strip()]
    rng.shuffle(sentences)
    return " ".join(sentences)


def perturb_nl_discourse_markers(prose: str, seed: int = 42) -> str:
    """P2: Replace discourse markers with synonyms."""
    result = prose
    for old, new in _DISCOURSE_SWAPS:
        result = result.replace(old, new)
    return result


def perturb_nl_expand(prose: str, seed: int = 42) -> str:
    """P3: Expand terse statements for more verbosity."""
    result = prose
    for old, new in _EXPANSION_PHRASES:
        result = result.replace(old, new)

    # Add transitional phrases between sentences
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', result) if s.strip()]
    transitions = ["Furthermore, ", "Additionally, ", "It is worth noting that ", "Notably, "]
    rng = random.Random(seed)
    expanded = [sentences[0]] if sentences else []
    for i, s in enumerate(sentences[1:], 1):
        if rng.random() < 0.4:
            # lowercase the first char
            if s and s[0].isupper():
                s = s[0].lower() + s[1:]
            expanded.append(transitions[i % len(transitions)] + s)
        else:
            expanded.append(s)
    return " ".join(expanded)


def perturb_nl_compress(prose: str, seed: int = 42) -> str:
    """P4: Compress verbose statements to be more terse."""
    result = prose
    for old, new in _COMPRESSION_MAP:
        result = result.replace(old, new)
    return result


def perturb_nl_voice_flip(prose: str, seed: int = 42) -> str:
    """P5: Flip active/passive voice in key sentences."""
    result = prose
    # Use sentence-level replacements to avoid greedy regex issues with periods in values
    result = result.replace(
        "The supporting facts come from:",
        "Supporting facts are provided by:"
    )

    # Flip step descriptions: "In step X, the Y operation yields Z."
    # The value Z may contain decimal points, so match up to sentence-final period
    def _flip_step(m: re.Match) -> str:
        step, op, val = m.group(1), m.group(2), m.group(3)
        return f"In step {step}, {val} is produced by the {op} operation."

    result = re.sub(
        r"In step (\d+), the (\w+) operation yields (-?[\d.]+(?:e[+-]?\d+)?)\.",
        _flip_step,
        result,
    )

    # Flip NLI label sentence
    result = re.sub(
        r"The NLI classification for this hypothesis is (\w+)\.",
        r"\1 is the NLI classification assigned to this hypothesis.",
        result,
    )

    # Flip hypothesis concern
    result = result.replace(
        "The hypothesis concerns a",
        "A concern of the hypothesis is a"
    )

    return result


# ---------------------------------------------------------------------------
# Perturbation dispatcher
# ---------------------------------------------------------------------------

_JSON_PERTURBATIONS = [
    ("P1_field_reorder", perturb_json_field_reorder),
    ("P2_compact", perturb_json_compact),
    ("P3_key_rename", perturb_json_key_rename),
    ("P4_value_format", perturb_json_value_format),
    ("P5_comment", perturb_json_comment),
]

_NL_PERTURBATIONS = [
    ("P1_sent_reorder", perturb_nl_sentence_reorder),
    ("P2_discourse_swap", perturb_nl_discourse_markers),
    ("P3_expand", perturb_nl_expand),
    ("P4_compress", perturb_nl_compress),
    ("P5_voice_flip", perturb_nl_voice_flip),
]


def generate_perturbations(
    item: DatasetItem,
    regime: str,
    k: int = 5,
    seed: int = 42,
) -> list[tuple[str, str, str]]:
    """Generate k perturbation variants for an item under a given regime.

    Args:
        item: The dataset item.
        regime: Base regime (R4, R5, FC_NL).
        k: Number of perturbations to generate (max 5).
        seed: Base random seed.

    Returns:
        List of (perturbation_id, perturbed_context, perturbation_type) tuples.
    """
    item_seed = seed + hash(item["id"]) % 10000

    if regime == "R4":
        gt = item["ground_truth"]
        perturbations = _JSON_PERTURBATIONS[:k]
        return [
            (pid, fn(gt, seed=item_seed), pid)
            for pid, fn in perturbations
        ]
    elif regime in ("R5", "FC_NL"):
        if regime == "R5":
            prose = item.get("token_matched_context", "")
        else:
            prose = item.get("format_control_nl", "")
        perturbations = _NL_PERTURBATIONS[:k]
        return [
            (pid, fn(prose, seed=item_seed), pid)
            for pid, fn in perturbations
        ]
    else:
        raise ValueError(f"Perturbation not supported for regime: {regime}")
