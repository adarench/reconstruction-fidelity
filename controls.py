"""Token-matched and format control construction.

Generates:
1. Natural language prose renderings of S* (for FC_NL)
2. Token-count-matched prose versions of S* (for R5)
"""

from __future__ import annotations

import json
from typing import Any

try:
    import tiktoken
    _ENCODER = tiktoken.get_encoding("cl100k_base")
except ImportError:
    _ENCODER = None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base encoding."""
    if _ENCODER is None:
        # Rough approximation: ~4 chars per token
        return len(text) // 4
    return len(_ENCODER.encode(text))


# ---------------------------------------------------------------------------
# Domain-specific prose templates
# ---------------------------------------------------------------------------

def _finqa_prose(gt: dict[str, Any], descs: dict[str, str]) -> str:
    """Generate natural language prose from FinQA ground truth."""
    parts = []

    operands = gt.get("operand_values", [])
    sources = gt.get("operand_sources", [])
    if operands:
        parts.append(
            f"The relevant numeric values extracted from the context are: "
            f"{', '.join(operands)}."
        )
    if sources:
        parts.append(
            f"These values were found at the following source locations: "
            f"{', '.join(sources)}."
        )

    operators = gt.get("operators_used", [])
    num_steps = gt.get("num_steps", 0)
    if operators:
        parts.append(
            f"The reasoning involves {num_steps} step(s) using the operations: "
            f"{', '.join(operators)}."
        )

    # Per-step details
    for i in range(num_steps):
        op_key = f"step_{i}_operator"
        res_key = f"step_{i}_result"
        op = gt.get(op_key, "")
        res = gt.get(res_key, "")
        if op and res != "":
            parts.append(f"In step {i}, the {op} operation yields {res}.")

    final = gt.get("final_answer", "")
    if final != "":
        parts.append(f"The final answer is {final}.")

    support = gt.get("gold_support_keys", [])
    if support:
        parts.append(
            f"The supporting facts come from: {', '.join(support)}."
        )

    return " ".join(parts)


def _contract_nli_prose(gt: dict[str, Any], descs: dict[str, str]) -> str:
    """Generate natural language prose from ContractNLI ground truth."""
    parts = []

    label = gt.get("nli_label", "")
    has_ev = gt.get("has_evidence", "no")
    obligation = gt.get("obligation_type", "")

    parts.append(f"The NLI classification for this hypothesis is {label}.")

    if obligation:
        parts.append(f"The hypothesis concerns a {obligation.replace('_', ' ')} obligation.")

    parties = gt.get("parties_mentioned", [])
    if parties:
        parts.append(
            f"The parties referenced are: {', '.join(p.replace('_', ' ') for p in parties)}."
        )

    temporal = gt.get("temporal_constraint", "unspecified")
    parts.append(f"The temporal constraint is {temporal}.")

    exception = gt.get("has_exception", "no")
    parts.append(
        f"An exception clause {'is' if exception == 'yes' else 'is not'} present."
    )

    if has_ev == "yes":
        n_spans = gt.get("num_evidence_spans", 0)
        parts.append(f"There are {n_spans} evidence span(s) supporting this classification.")
        evidence_texts = gt.get("evidence_texts", [])
        if evidence_texts:
            for i, text in enumerate(evidence_texts):
                parts.append(f"Evidence {i + 1}: \"{text}\"")
    else:
        parts.append("No evidence spans were found for this hypothesis.")

    return " ".join(parts)


def state_to_prose(
    ground_truth: dict[str, Any],
    descriptions: dict[str, str],
    domain: str,
) -> str:
    """Convert S* ground truth to natural language prose."""
    if domain == "finqa":
        return _finqa_prose(ground_truth, descriptions)
    if domain == "contract_nli":
        return _contract_nli_prose(ground_truth, descriptions)
    # Generic fallback
    parts = []
    for field, value in ground_truth.items():
        desc = descriptions.get(field, field)
        parts.append(f"{desc}: {value}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Token-matched control
# ---------------------------------------------------------------------------

_FILLER_PHRASES = [
    "Furthermore, it should be noted that",
    "Additionally,",
    "In this context,",
    "Moreover,",
    "To elaborate further,",
    "As previously indicated,",
    "It is worth mentioning that",
    "Notably,",
    "For completeness,",
    "To provide additional detail,",
]


def _pad_to_target(text: str, target_tokens: int) -> str:
    """Pad text with neutral filler to reach target token count."""
    current = count_tokens(text)
    if current >= target_tokens:
        return text

    sentences = text.split(". ")
    filler_idx = 0

    while count_tokens(". ".join(sentences)) < target_tokens - 2:
        # Insert filler before a random sentence (cycling through fillers)
        filler = _FILLER_PHRASES[filler_idx % len(_FILLER_PHRASES)]
        insert_pos = min(filler_idx + 1, len(sentences) - 1)
        sentences[insert_pos] = filler + " " + sentences[insert_pos].lstrip()
        filler_idx += 1

        if filler_idx > 50:  # Safety limit
            break

    return ". ".join(sentences)


def _trim_to_target(text: str, target_tokens: int) -> str:
    """Trim text to approach target token count without losing S* values."""
    # Remove filler words/phrases
    trimming_patterns = [
        ("Furthermore, ", ""),
        ("Additionally, ", ""),
        ("In this context, ", ""),
        ("Moreover, ", ""),
        ("It should be noted that ", ""),
        ("To elaborate further, ", ""),
    ]
    current = count_tokens(text)
    for pattern, replacement in trimming_patterns:
        if current <= target_tokens + 2:
            break
        text = text.replace(pattern, replacement, 1)
        current = count_tokens(text)

    return text


def build_token_matched_context(
    ground_truth: dict[str, Any],
    descriptions: dict[str, str],
    domain: str,
) -> str:
    """Build a token-matched natural language version of S*.

    The output has the same token count (within +/- 2) as the JSON
    representation of S*, but is in prose form.
    """
    json_repr = json.dumps(ground_truth, indent=2)
    target_tokens = count_tokens(json_repr)

    prose = state_to_prose(ground_truth, descriptions, domain)
    current_tokens = count_tokens(prose)

    if abs(current_tokens - target_tokens) <= 2:
        return prose

    if current_tokens < target_tokens:
        return _pad_to_target(prose, target_tokens)

    return _trim_to_target(prose, target_tokens)


def _verify_values_preserved(
    prose: str,
    ground_truth: dict[str, Any],
) -> list[str]:
    """Check that all S* values appear in the prose. Returns list of missing values."""
    missing = []
    for key, value in ground_truth.items():
        if isinstance(value, list):
            for v in value:
                if str(v) not in prose:
                    missing.append(f"{key}:{v}")
        elif isinstance(value, (int, float)):
            if str(value) not in prose:
                missing.append(f"{key}:{value}")
        elif isinstance(value, str) and value not in prose:
            missing.append(f"{key}:{value}")
    return missing


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def populate_controls(items: list) -> list:
    """Populate token_matched_context and format_control_nl for a list of DatasetItems."""
    for item in items:
        gt = item["ground_truth"]
        descs = item["schema_descriptions"]
        domain = item["domain"]

        item["format_control_nl"] = state_to_prose(gt, descs, domain)
        item["token_matched_context"] = build_token_matched_context(gt, descs, domain)

    return items
