"""Experimental regime definitions (R1-R5, FC_NL).

Each regime determines what context is provided to the model.
"""

from __future__ import annotations

import json
from typing import Any

from schemas import DatasetItem


def get_context_for_regime(item: DatasetItem, regime: str) -> str | None:
    """Return the context string for a given regime.

    Args:
        item: The dataset item.
        regime: One of "R1", "R2", "R3", "R4", "R5", "FC_NL".

    Returns:
        Context string, or None for R1 (no context).
    """
    if regime == "R1":
        return None

    if regime == "R2":
        return item["context"]

    if regime == "R3":
        evidence = item.get("gold_evidence", [])
        if not evidence:
            return ""
        return "\n\n".join(evidence)

    if regime == "R4":
        return json.dumps(item["ground_truth"], indent=2)

    if regime == "R5":
        matched = item.get("token_matched_context", "")
        if not matched:
            # Fallback: generate on-the-fly if not pre-computed
            from controls import state_to_prose
            return state_to_prose(item["ground_truth"], item["schema_descriptions"], item["domain"])
        return matched

    if regime == "FC_NL":
        nl = item.get("format_control_nl", "")
        if not nl:
            from controls import state_to_prose
            return state_to_prose(item["ground_truth"], item["schema_descriptions"], item["domain"])
        return nl

    raise ValueError(f"Unknown regime: {regime}")


def get_context_label(regime: str) -> str:
    """Human-readable label for a regime's context type."""
    labels = {
        "R1": "No context provided",
        "R2": "Context",
        "R3": "Evidence",
        "R4": "Structured state (JSON)",
        "R5": "Summary",
        "FC_NL": "Structured state (prose)",
    }
    return labels.get(regime, "Context")


def is_valid_combination(regime: str, prompting: str) -> bool:
    """Check if a (regime, prompting) pair is valid."""
    import config
    return (regime, prompting) in config.VALID_COMBINATIONS
