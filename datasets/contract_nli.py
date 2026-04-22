"""ContractNLI dataset loader and S* extraction pipeline.

Loads the ContractNLI dataset from the original Stanford JSON distribution,
extracts evidence spans and structured entities, and produces DatasetItem
instances with ground truth state.

NOTE: The HuggingFace version (kiddothe2b/contract-nli) loses evidence span
annotations and is NOT suitable. This module expects the original JSON from
https://stanfordnlp.github.io/contract-nli/
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import config
from schemas import (
    DatasetItem,
    EvidenceSpan,
    HypothesisAnnotation,
    NLILabel,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(data_dir: str, split: str) -> tuple[list[dict], dict]:
    """Load a ContractNLI JSON split.

    Returns (documents, labels) where:
      - documents is a list of document dicts
      - labels maps hypothesis key to {short_description, hypothesis}
    """
    path = Path(data_dir) / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"ContractNLI data not found at {path}. "
            f"Download from https://stanfordnlp.github.io/contract-nli/ "
            f"and place files in {data_dir}/"
        )
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = data.get("documents", [])
    labels = data.get("labels", {})
    return documents, labels


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def _normalize_whitespace(text: str) -> str:
    """Collapse whitespace runs and strip."""
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Evidence span extraction
# ---------------------------------------------------------------------------

def extract_evidence_spans(
    document: dict,
    hypothesis_key: str,
) -> list[EvidenceSpan]:
    """Extract evidence spans for a (document, hypothesis) pair.

    The document has:
      - 'spans': list of [char_start, char_end] pairs
      - 'annotation_sets': list of annotation sets, each with
        'annotations': {hypothesis_key: {choice, spans}}

    Evidence spans are indices into document['spans'].
    """
    annotation_sets = document.get("annotation_sets", [])
    if not annotation_sets:
        return []

    annotations = annotation_sets[0].get("annotations", {})
    annot = annotations.get(hypothesis_key)
    if annot is None:
        return []

    span_indices = annot.get("spans", [])
    doc_spans = document.get("spans", [])
    doc_text = document.get("text", "")

    evidence: list[EvidenceSpan] = []
    for span_idx in sorted(span_indices):
        if span_idx < len(doc_spans):
            char_start, char_end = doc_spans[span_idx]
            text = _normalize_whitespace(doc_text[char_start:char_end])
            evidence.append(EvidenceSpan(
                span_index=span_idx,
                char_start=char_start,
                char_end=char_end,
                text=text,
            ))

    return evidence


# ---------------------------------------------------------------------------
# Entity extraction (rule-based)
# ---------------------------------------------------------------------------

_PARTY_PATTERNS = [
    (re.compile(r"\b(?:disclosing\s+party|discloser|owner)\b", re.I), "disclosing_party"),
    (re.compile(r"\b(?:receiving\s+party|recipient|receiver)\b", re.I), "receiving_party"),
    (re.compile(r"\b(?:company|employer)\b", re.I), "company"),
    (re.compile(r"\b(?:contractor|consultant)\b", re.I), "contractor"),
]

_TEMPORAL_PATTERNS = [
    (re.compile(r"\d+\s*years?", re.I), "limited"),
    (re.compile(r"\d+\s*months?", re.I), "limited"),
    (re.compile(r"perpetual|indefinite|survive.*termination|no.*expir", re.I), "perpetual"),
    (re.compile(r"during.*term|term\s+of|period\s+of", re.I), "limited"),
]

_EXCEPTION_PATTERN = re.compile(
    r"\b(?:except|unless|excluding|other\s+than|provided\s+that|notwithstanding|"
    r"does\s+not\s+(?:include|apply)|shall\s+not\s+apply\s+to)\b",
    re.I,
)


def extract_parties(evidence_text: str) -> list[str]:
    """Extract normalized party references from evidence text."""
    parties: list[str] = []
    seen: set[str] = set()
    for pattern, canonical in _PARTY_PATTERNS:
        if pattern.search(evidence_text) and canonical not in seen:
            parties.append(canonical)
            seen.add(canonical)
    return sorted(parties)


def extract_temporal_constraint(evidence_text: str) -> str:
    """Extract temporal constraint from evidence text."""
    if not evidence_text:
        return "none"
    for pattern, label in _TEMPORAL_PATTERNS:
        if pattern.search(evidence_text):
            return label
    return "unspecified"


def extract_has_exception(evidence_text: str) -> str:
    """Detect exception clauses in evidence text."""
    if not evidence_text:
        return "no"
    return "yes" if _EXCEPTION_PATTERN.search(evidence_text) else "no"


# ---------------------------------------------------------------------------
# S* construction
# ---------------------------------------------------------------------------

def build_hypothesis_annotation(
    document: dict,
    hypothesis_key: str,
    labels: dict,
) -> HypothesisAnnotation | None:
    """Build structured state for one (document, hypothesis) pair."""
    annotation_sets = document.get("annotation_sets", [])
    if not annotation_sets:
        return None

    annotations = annotation_sets[0].get("annotations", {})
    annot = annotations.get(hypothesis_key)
    if annot is None:
        return None

    choice = annot.get("choice", "")
    try:
        nli_label = NLILabel(choice)
    except ValueError:
        logger.warning(
            "Invalid NLI label '%s' for doc=%s hyp=%s",
            choice, document.get("id"), hypothesis_key,
        )
        return None

    hypothesis_info = labels.get(hypothesis_key, {})
    hypothesis_text = hypothesis_info.get("hypothesis", "")
    hypothesis_short = hypothesis_info.get("short_description", "")

    evidence_spans = extract_evidence_spans(document, hypothesis_key)
    evidence_concat = " [...] ".join(s.text for s in evidence_spans) if evidence_spans else ""

    parties = extract_parties(evidence_concat)
    obligation_type = config.HYPOTHESIS_OBLIGATION_MAP.get(hypothesis_key)
    temporal = extract_temporal_constraint(evidence_concat)
    has_exception = extract_has_exception(evidence_concat)

    # For NotMentioned, reset entity fields to defaults
    if nli_label == NLILabel.NOT_MENTIONED:
        parties = []
        temporal = "none"
        has_exception = "no"

    return HypothesisAnnotation(
        document_id=document.get("id", ""),
        hypothesis_key=hypothesis_key,
        hypothesis_text=hypothesis_text,
        hypothesis_short=hypothesis_short,
        nli_label=nli_label,
        evidence_spans=evidence_spans,
        num_evidence_spans=len(evidence_spans),
        evidence_text_concatenated=evidence_concat,
        parties=parties,
        obligation_type=obligation_type,
        temporal_constraint=temporal,
        has_exception=has_exception,
    )


# ---------------------------------------------------------------------------
# Flatten to DatasetItem ground_truth
# ---------------------------------------------------------------------------

CONTRACT_NLI_SCHEMA: dict[str, str] = {
    "nli_label": "categorical",
    "has_evidence": "categorical",
    "num_evidence_spans": "numeric",
    "evidence_span_indices": "list",
    "evidence_texts": "list",
    "obligation_type": "categorical",
    "parties_mentioned": "list",
    "temporal_constraint": "categorical",
    "has_exception": "categorical",
}

CONTRACT_NLI_DESCRIPTIONS: dict[str, str] = {
    "nli_label": "NLI classification: Entailment, Contradiction, or NotMentioned",
    "has_evidence": "Whether evidence spans exist in the document",
    "num_evidence_spans": "Count of evidence spans supporting the label",
    "evidence_span_indices": "Indices into document span array for evidence",
    "evidence_texts": "Text content of each evidence span",
    "obligation_type": "Type of contractual obligation the hypothesis concerns",
    "parties_mentioned": "Parties referenced in evidence",
    "temporal_constraint": "Whether obligation has temporal bounds",
    "has_exception": "Whether evidence contains an exception clause",
}

CONTRACT_NLI_WEIGHTS: dict[str, float] = {
    "nli_label": 0.30,
    "evidence_texts": 0.20,
    "obligation_type": 0.10,
    "parties_mentioned": 0.10,
    "evidence_span_indices": 0.10,
    "num_evidence_spans": 0.05,
    "has_evidence": 0.05,
    "temporal_constraint": 0.05,
    "has_exception": 0.05,
}


def flatten_annotation(
    annot: HypothesisAnnotation,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str], dict[str, float]]:
    """Flatten a HypothesisAnnotation into DatasetItem-compatible dicts."""
    gt: dict[str, Any] = {
        "nli_label": annot.nli_label.value,
        "has_evidence": "yes" if annot.num_evidence_spans > 0 else "no",
        "num_evidence_spans": annot.num_evidence_spans,
        "evidence_span_indices": [str(s.span_index) for s in annot.evidence_spans],
        "evidence_texts": [s.text for s in annot.evidence_spans],
        "obligation_type": annot.obligation_type or "unknown",
        "parties_mentioned": annot.parties,
        "temporal_constraint": annot.temporal_constraint or "unspecified",
        "has_exception": annot.has_exception or "no",
    }

    return gt, dict(CONTRACT_NLI_SCHEMA), dict(CONTRACT_NLI_DESCRIPTIONS), dict(CONTRACT_NLI_WEIGHTS)


# ---------------------------------------------------------------------------
# Gold evidence extraction (for R3)
# ---------------------------------------------------------------------------

def extract_gold_evidence_texts(
    annot: HypothesisAnnotation,
) -> list[str]:
    """Get gold evidence span texts in document order."""
    return [s.text for s in annot.evidence_spans]


# ---------------------------------------------------------------------------
# Main generation entry point
# ---------------------------------------------------------------------------

def _build_item(
    document: dict,
    annot: HypothesisAnnotation,
    labels: dict,
    split: str,
) -> DatasetItem:
    """Build a DatasetItem from a HypothesisAnnotation."""
    gt, schema, descs, weights = flatten_annotation(annot)
    gold_evidence = extract_gold_evidence_texts(annot)

    doc_text = document.get("text", "")
    question = (
        f"Based on the contract, does the following hold: "
        f"'{annot.hypothesis_text}'? "
        f"Answer: Entailment, Contradiction, or NotMentioned."
    )

    item_id = f"cnli_{split}_{annot.document_id}_{annot.hypothesis_key}"
    return DatasetItem(
        id=f"{item_id}_base",
        base_id=item_id,
        domain="contract_nli",
        variant="base",
        context=doc_text,
        question=question,
        schema=schema,
        schema_descriptions=descs,
        field_weights=weights,
        ground_truth=gt,
        answer=annot.nli_label.value,
        answer_choices=["Entailment", "Contradiction", "NotMentioned"],
        gold_evidence=gold_evidence,
        token_matched_context="",  # Populated by controls.py
        format_control_nl="",      # Populated by controls.py
    )


def generate(
    data_dir: str | None = None,
    splits: list[str] | None = None,
    max_per_split: int | None = None,
) -> list[DatasetItem]:
    """Generate DatasetItems from ContractNLI.

    Args:
        data_dir: Path to ContractNLI JSON files. Defaults to config.CONTRACT_NLI_DATA_DIR.
        splits: Which splits to load. Defaults to ["dev"].
        max_per_split: Maximum items per split (for testing/pilots).
    """
    if data_dir is None:
        data_dir = config.CONTRACT_NLI_DATA_DIR
    if splits is None:
        splits = ["dev"]

    items: list[DatasetItem] = []
    skipped = 0

    for split in splits:
        documents, labels = load_split(data_dir, split)

        count = 0
        for document in documents:
            for hyp_key in sorted(labels.keys()):
                if max_per_split is not None and count >= max_per_split:
                    break

                annot = build_hypothesis_annotation(document, hyp_key, labels)
                if annot is None:
                    skipped += 1
                    continue

                item = _build_item(document, annot, labels, split)
                items.append(item)
                count += 1

            if max_per_split is not None and count >= max_per_split:
                break

    logger.info(
        "ContractNLI: generated %d items, skipped %d across splits %s",
        len(items), skipped, splits,
    )
    return items
