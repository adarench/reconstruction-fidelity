"""Scoring functions for reconstruction fidelity measurement.

Provides field-level scorers, RF computation, error classification,
and answer-level accuracy helpers.
"""

from __future__ import annotations
from typing import Any

import config


# ---------------------------------------------------------------------------
# Field-level scoring functions
# ---------------------------------------------------------------------------

def _normalize(val: Any) -> str:
    """Lowercase stripped string representation."""
    if val is None:
        return ""
    return str(val).strip().lower()


def score_categorical(pred: Any, truth: Any) -> float:
    """Exact match after normalization. Returns 1.0 or 0.0."""
    if pred is None:
        return 0.0
    return 1.0 if _normalize(pred) == _normalize(truth) else 0.0


def score_numeric(pred: Any, truth: float, tolerance: float = 0.01) -> float:
    """Returns 1.0 if |pred - truth| <= tolerance, else 0.0."""
    try:
        return 1.0 if abs(float(pred) - float(truth)) <= tolerance else 0.0
    except (ValueError, TypeError):
        return 0.0


def score_list(pred: Any, truth: list) -> float:
    """Set-based F1 score. Items compared after normalization."""
    if not isinstance(pred, list):
        return 0.0
    pred_set = {_normalize(x) for x in pred}
    truth_set = {_normalize(x) for x in truth}
    if not truth_set:
        return 1.0 if not pred_set else 0.0
    if not pred_set:
        return 0.0
    intersection = pred_set & truth_set
    precision = len(intersection) / len(pred_set)
    recall = len(intersection) / len(truth_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Field dispatcher
# ---------------------------------------------------------------------------

def score_field(
    pred_val: Any,
    truth_val: Any,
    field_type: str,
    domain: str | None = None,
    field_name: str | None = None,
) -> float:
    """Score a single field based on its declared type."""
    if field_type == "categorical":
        return score_categorical(pred_val, truth_val)
    elif field_type == "numeric":
        tol = config.NUMERIC_TOLERANCES.get(
            (domain, field_name), config.DEFAULT_TOLERANCE
        )
        return score_numeric(pred_val, truth_val, tol)
    elif field_type == "list":
        return score_list(pred_val, truth_val)
    else:
        raise ValueError(f"Unknown field type: {field_type}")


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------

def classify_field_error(pred_val: Any, score: float) -> str:
    """Classify a field prediction into an error category.

    Returns one of: 'missing', 'incorrect', 'partial', 'correct'.
    """
    if pred_val is None:
        return "missing"
    if score == 0.0:
        return "incorrect"
    if score < 1.0:
        return "partial"
    return "correct"


# ---------------------------------------------------------------------------
# Reconstruction Fidelity (RF)
# ---------------------------------------------------------------------------

def compute_fidelity(
    predicted_state: dict[str, Any],
    ground_truth: dict[str, Any],
    schema: dict[str, str],
    field_weights: dict[str, float],
    domain: str | None = None,
) -> tuple[float, float, dict[str, float], dict[str, str]]:
    """Compute reconstruction fidelity between predicted and ground truth state.

    Returns:
        (rf_uniform, rf_weighted, field_scores, field_errors)
    """
    field_scores: dict[str, float] = {}
    field_errors: dict[str, str] = {}

    for field, ftype in schema.items():
        pred_val = predicted_state.get(field)
        truth_val = ground_truth[field]
        score = score_field(pred_val, truth_val, ftype, domain, field)
        field_scores[field] = score
        field_errors[field] = classify_field_error(pred_val, score)

    n = len(field_scores)
    rf_uniform = sum(field_scores.values()) / n if n else 0.0
    rf_weighted = sum(
        field_weights.get(f, 1.0 / n) * field_scores[f] for f in schema
    )
    return rf_uniform, rf_weighted, field_scores, field_errors


# ---------------------------------------------------------------------------
# Answer-level helpers
# ---------------------------------------------------------------------------

def exact_match(pred: str, truth: str) -> bool:
    """Case-insensitive exact match for final answers."""
    return _normalize(pred) == _normalize(truth)


def parse_answer(raw: str, choices: list[str]) -> str:
    """Extract the chosen answer from raw LLM output.

    Strategy (in order):
    1. Look for "ANSWER: X" pattern (from CoT prompts)
    2. Try letter-prefix matching (A), B), etc.)
    3. Try substring match against choices
    4. Try to extract a number (for numeric answers)
    5. Fall back to stripped raw text
    """
    import re

    raw_stripped = raw.strip()
    raw_lower = raw_stripped.lower()

    # 1. Look for "ANSWER: X" pattern (last occurrence)
    answer_match = re.findall(r"(?:ANSWER|Answer|answer)\s*:\s*(.+)", raw_stripped)
    if answer_match:
        extracted = answer_match[-1].strip().rstrip(".")
        # Check if it matches a choice exactly
        for choice in choices:
            if choice.lower() == extracted.lower():
                return choice
        # Check if it's a letter referencing a choice (A, B, C, etc.)
        if len(extracted) <= 2:
            for i, choice in enumerate(choices):
                letter = chr(65 + i)
                if extracted.upper().rstrip(")*. ") == letter:
                    return choice
        # Try to extract just a number from the ANSWER line (for FinQA)
        nums = re.findall(r"-?[\d,]+\.?\d*", extracted)
        if nums:
            return nums[0].replace(",", "")
        return extracted

    # 2. Try letter prefix: "A)", "B)", "A.", or just "A"
    for i, choice in enumerate(choices):
        letter = chr(65 + i)
        letter_lower = letter.lower()
        if (raw_lower.startswith(f"{letter_lower})") or
            raw_lower.startswith(f"{letter_lower}.") or
            raw_stripped == letter or
            raw_lower == letter_lower):
            return choice

    # 3. Try substring match against choices
    matches = [c for c in choices if c.lower() in raw_lower]
    if len(matches) == 1:
        return matches[0]

    # 4. Try to extract a number (for numeric answers like FinQA)
    # Look for the last number in the response
    numbers = re.findall(r"-?[\d,]+\.?\d*", raw_stripped)
    if numbers and len(choices) == 1:
        # Single-choice = open-ended numeric answer
        last_num = numbers[-1].replace(",", "")
        return last_num

    # 5. For short responses, return as-is
    if len(raw_stripped) < 100:
        return raw_stripped

    # 6. Last resort: return first line
    first_line = raw_stripped.split("\n")[0].strip()
    return first_line
