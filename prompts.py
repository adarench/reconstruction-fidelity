"""Prompting baselines composable with experimental regimes.

Four baselines:
- vanilla: direct question
- cot: chain-of-thought
- ce: constrained extraction (two-phase)
- retrieval: BM25 top-k retrieval from context
"""

from __future__ import annotations

import json
import re
from typing import Any

import config
from schemas import DatasetItem
from conditions import get_context_for_regime, get_context_label


# ---------------------------------------------------------------------------
# BM25 retrieval helper
# ---------------------------------------------------------------------------

def _bm25_retrieve(context: str, question: str, top_k: int = 5) -> str:
    """Retrieve top-k sentences from context using BM25 scoring."""
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        # Fallback: return first k sentences
        sentences = re.split(r"(?<=[.!?])\s+", context)
        return " ".join(sentences[:top_k])

    sentences = re.split(r"(?<=[.!?])\s+", context)
    if not sentences:
        return context

    tokenized = [s.lower().split() for s in sentences]
    bm25 = BM25Okapi(tokenized)
    query_tokens = question.lower().split()
    scores = bm25.get_scores(query_tokens)

    ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    top_indices = sorted(ranked[:top_k])  # Preserve document order
    return " ".join(sentences[i] for i in top_indices)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def build_vanilla_prompt(
    item: DatasetItem,
    regime: str,
) -> str:
    """Direct question prompt."""
    context = get_context_for_regime(item, regime)
    label = get_context_label(regime)
    question = item["question"]
    choices = item["answer_choices"]

    parts = []
    if context is not None:
        parts.append(f"{label}:\n{context}")
        parts.append("")

    parts.append(f"Question: {question}")

    if len(choices) > 1 and not all(c == choices[0] for c in choices):
        choices_str = "\n".join(f"  {chr(65+i)}) {c}" for i, c in enumerate(choices))
        parts.append(f"\nAnswer choices:\n{choices_str}")

    if context is None:
        parts.append(
            "\nAnswer using only your existing knowledge. "
            "Do not assume any specific context has been provided."
        )
    else:
        parts.append(f"\nBased on the {label.lower()} above, provide your answer.")

    parts.append("\nProvide only your final answer, nothing else.")
    return "\n".join(parts)


def build_cot_prompt(
    item: DatasetItem,
    regime: str,
) -> str:
    """Chain-of-thought prompt."""
    context = get_context_for_regime(item, regime)
    label = get_context_label(regime)
    question = item["question"]
    choices = item["answer_choices"]

    parts = []
    if context is not None:
        parts.append(f"{label}:\n{context}")
        parts.append("")

    parts.append(f"Question: {question}")

    if len(choices) > 1 and not all(c == choices[0] for c in choices):
        choices_str = "\n".join(f"  {chr(65+i)}) {c}" for i, c in enumerate(choices))
        parts.append(f"\nAnswer choices:\n{choices_str}")

    parts.append(
        "\nThink step by step before answering. Show your reasoning, "
        "then provide your final answer on the last line prefixed with 'ANSWER: '."
    )
    return "\n".join(parts)


def build_ce_phase1_prompt(
    item: DatasetItem,
    regime: str,
) -> str:
    """Constrained extraction Phase 1: extract structured state from context."""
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

    parts.append("Extract the following fields from the context as JSON:")
    parts.append(json.dumps(schema_with_descs, indent=2))
    parts.append("")
    parts.append(
        "For each field, extract the value from the context. "
        "Use the field descriptions as guidance for what to extract."
    )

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


def build_ce_phase2_prompt(
    item: DatasetItem,
    extracted_state: dict[str, Any],
) -> str:
    """Constrained extraction Phase 2: answer from extracted state."""
    question = item["question"]
    choices = item["answer_choices"]

    parts = [
        "Given the following extracted state:",
        json.dumps(extracted_state, indent=2),
        "",
        f"Question: {question}",
    ]

    if len(choices) > 1 and not all(c == choices[0] for c in choices):
        choices_str = "\n".join(f"  {chr(65+i)}) {c}" for i, c in enumerate(choices))
        parts.append(f"\nAnswer choices:\n{choices_str}")

    parts.append("\nProvide only your final answer, nothing else.")
    return "\n".join(parts)


def build_retrieval_prompt(
    item: DatasetItem,
    regime: str,
    top_k: int | None = None,
) -> str:
    """Retrieval baseline prompt: BM25 top-k from context."""
    if top_k is None:
        top_k = config.BM25_TOP_K

    context = get_context_for_regime(item, regime)
    if context is None:
        return build_vanilla_prompt(item, regime)

    retrieved = _bm25_retrieve(context, item["question"], top_k)
    question = item["question"]
    choices = item["answer_choices"]

    parts = [
        "Retrieved evidence:",
        retrieved,
        "",
        f"Question: {question}",
    ]

    if len(choices) > 1 and not all(c == choices[0] for c in choices):
        choices_str = "\n".join(f"  {chr(65+i)}) {c}" for i, c in enumerate(choices))
        parts.append(f"\nAnswer choices:\n{choices_str}")

    parts.append("\nBased on the retrieved evidence above, provide your answer.")
    parts.append("\nProvide only your final answer, nothing else.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Extraction probe (for measuring RF on non-CE conditions)
# ---------------------------------------------------------------------------

def build_extraction_probe_prompt(
    item: DatasetItem,
    model_output: str,
) -> str:
    """Post-hoc extraction probe: extract structured state from model output."""
    schema_with_descs = {
        field: item["schema_descriptions"].get(field, field)
        for field in item["schema"]
    }

    parts = [
        "The following is a model's response to a question:",
        model_output,
        "",
        "Extract the following structured fields from the response as JSON:",
        json.dumps(schema_with_descs, indent=2),
        "",
        "If a field cannot be determined from the response, set it to null.",
        "Respond with ONLY valid JSON.",
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Unified prompt builder
# ---------------------------------------------------------------------------

def build_prompt(
    item: DatasetItem,
    regime: str,
    prompting: str,
    **kwargs,
) -> str | tuple[str, str]:
    """Build the prompt for a given (regime, prompting) combination.

    For 'ce' prompting, returns a tuple of (phase1_prompt, phase2_prompt_template).
    For all others, returns a single prompt string.
    """
    if prompting == "vanilla":
        return build_vanilla_prompt(item, regime)
    if prompting == "cot":
        return build_cot_prompt(item, regime)
    if prompting == "ce":
        return build_ce_phase1_prompt(item, regime)
    if prompting == "retrieval":
        return build_retrieval_prompt(item, regime, **kwargs)
    raise ValueError(f"Unknown prompting baseline: {prompting}")
