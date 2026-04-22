"""Alignment degradation ablations for structured and NL representations.

Six ablation levels (A1-A6) that preserve task-relevant information
while degrading alignment quality:
  A1: Field/sentence shuffle
  A2: Label/header obfuscation
  A3: Separation of linked quantities
  A4: Referential indirection
  A5: Embedding in filler text
  A6: Combined (A1 + A2 + A3)
"""

from __future__ import annotations

import copy
import json
import random
import re
from typing import Any

from schemas import DatasetItem

ABLATION_LEVELS = ["A1", "A2", "A3", "A4", "A5", "A6"]

# ---------------------------------------------------------------------------
# Domain-plausible filler for A5 embedding
# ---------------------------------------------------------------------------

_FINQA_FILLER = [
    "The company reported strong compliance with regulatory frameworks.",
    "Market conditions remained relatively stable during the period.",
    "Management discussed ongoing strategic initiatives in the earnings call.",
    "Capital expenditure plans were reviewed by the board of directors.",
    "The audit committee noted no material weaknesses in internal controls.",
    "Foreign exchange fluctuations had a limited impact on consolidated results.",
    "The firm continued to invest in technology infrastructure upgrades.",
    "Employee headcount remained flat compared to the prior quarter.",
]

_CNLI_FILLER = [
    "The parties acknowledge that this agreement is governed by applicable law.",
    "All notices under this agreement shall be delivered in writing.",
    "This section is intended to complement the general provisions herein.",
    "The obligations set forth herein shall be binding upon successors and assigns.",
    "Each party represents that it has the authority to enter into this agreement.",
    "Amendments to this agreement must be made in writing and signed by both parties.",
    "The waiver of any provision shall not constitute a waiver of any other provision.",
    "This agreement may be executed in counterparts, each of which shall be deemed an original.",
]

# ---------------------------------------------------------------------------
# Key renaming maps for A2 (obfuscation)
# ---------------------------------------------------------------------------

_GENERIC_KEY_MAP = {}  # built dynamically per item


def _obfuscated_keys(keys: list[str]) -> dict[str, str]:
    """Map descriptive field names to opaque generic names."""
    return {k: f"field_{i+1}" for i, k in enumerate(keys)}


# ---------------------------------------------------------------------------
# JSON ablations (applied to R4 ground_truth)
# ---------------------------------------------------------------------------

def ablate_json_shuffle(gt: dict[str, Any], seed: int = 42) -> str:
    """A1: Randomize JSON key order."""
    rng = random.Random(seed)
    keys = list(gt.keys())
    rng.shuffle(keys)
    shuffled = {k: gt[k] for k in keys}
    return json.dumps(shuffled, indent=2)


def ablate_json_obfuscate_keys(gt: dict[str, Any], seed: int = 42) -> str:
    """A2: Replace descriptive field names with opaque generic labels."""
    key_map = _obfuscated_keys(list(gt.keys()))
    obfuscated = {key_map[k]: v for k, v in gt.items()}
    return json.dumps(obfuscated, indent=2)


def ablate_json_separate(gt: dict[str, Any], seed: int = 42) -> str:
    """A3: Split linked quantities into two separate JSON blocks.

    Separates operand values from their sources, operators from results,
    etc. — preserving all information but breaking locality.
    """
    rng = random.Random(seed)
    keys = list(gt.keys())
    rng.shuffle(keys)
    mid = len(keys) // 2
    block_a = {k: gt[k] for k in keys[:mid]}
    block_b = {k: gt[k] for k in keys[mid:]}
    return (
        "Block 1:\n" + json.dumps(block_a, indent=2) +
        "\n\nBlock 2:\n" + json.dumps(block_b, indent=2)
    )


def ablate_json_indirect(gt: dict[str, Any], seed: int = 42) -> str:
    """A4: Replace some direct values with cross-references.

    E.g., instead of "final_answer": 0.4, write
    "final_answer": "see computed value in step_0_result below"
    """
    rng = random.Random(seed)
    result = {}
    keys = list(gt.keys())
    # Pick ~40% of fields to make indirect
    n_indirect = max(1, len(keys) * 2 // 5)
    indirect_keys = set(rng.sample(keys, min(n_indirect, len(keys))))

    # Build reference targets — map indirect keys to other keys that hold the value
    for k in keys:
        if k in indirect_keys:
            # Find another key to reference, or use a generic reference
            other_keys = [ok for ok in keys if ok != k and ok not in indirect_keys]
            if other_keys:
                ref_target = rng.choice(other_keys)
                result[k] = f"(refer to '{ref_target}' for related context)"
            else:
                result[k] = "(value provided elsewhere in this document)"
        else:
            result[k] = gt[k]

    # Append an addendum with the actual values of indirect keys
    addendum = {k: gt[k] for k in indirect_keys}
    return (
        json.dumps(result, indent=2) +
        "\n\nAddendum — referenced values:\n" +
        json.dumps(addendum, indent=2)
    )


def ablate_json_embed(gt: dict[str, Any], domain: str = "finqa", seed: int = 42) -> str:
    """A5: Embed state information inside irrelevant filler keys."""
    rng = random.Random(seed)
    filler_pool = _FINQA_FILLER if domain == "finqa" else _CNLI_FILLER

    result = {}
    filler_idx = 0
    for k, v in gt.items():
        # Insert filler key before each real key
        filler_text = filler_pool[filler_idx % len(filler_pool)]
        result[f"_context_note_{filler_idx}"] = filler_text
        filler_idx += 1
        result[k] = v

    # Add trailing filler
    for i in range(3):
        result[f"_supplementary_{i}"] = filler_pool[(filler_idx + i) % len(filler_pool)]

    return json.dumps(result, indent=2)


def ablate_json_combined(gt: dict[str, Any], domain: str = "finqa", seed: int = 42) -> str:
    """A6: Combined — shuffle + obfuscate + separate."""
    rng = random.Random(seed)

    # First shuffle
    keys = list(gt.keys())
    rng.shuffle(keys)

    # Then obfuscate
    key_map = _obfuscated_keys(keys)

    # Then separate into two blocks
    mid = len(keys) // 2
    block_a = {key_map[k]: gt[k] for k in keys[:mid]}
    block_b = {key_map[k]: gt[k] for k in keys[mid:]}

    return (
        "Section A:\n" + json.dumps(block_a, indent=2) +
        "\n\nSection B:\n" + json.dumps(block_b, indent=2)
    )


# ---------------------------------------------------------------------------
# NL ablations (applied to R5/FC_NL prose)
# ---------------------------------------------------------------------------

def ablate_nl_shuffle(prose: str, seed: int = 42) -> str:
    """A1: Shuffle sentence order in the prose."""
    rng = random.Random(seed)
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', prose) if s.strip()]
    rng.shuffle(sentences)
    return " ".join(sentences)


def ablate_nl_obfuscate(prose: str, seed: int = 42) -> str:
    """A2: Replace descriptive phrases with generic ones."""
    replacements = [
        (r"The relevant numeric values extracted from the context are", "The values noted are"),
        (r"These values were found at the following source locations", "Sources include"),
        (r"The reasoning involves", "There are"),
        (r"step\(s\) using the operations", "step(s) with"),
        (r"In step (\d+), the (\w+) operation yields", r"Step \1 gives"),
        (r"The final answer is", "Result:"),
        (r"The supporting facts come from", "From"),
        (r"The NLI classification for this hypothesis is", "Classification:"),
        (r"The hypothesis concerns a", "Regarding a"),
        (r"The parties referenced are", "Parties:"),
        (r"The temporal constraint is", "Time:"),
        (r"An exception clause (is|is not) present", r"Exception: \1"),
        (r"There are (\d+) evidence span\(s\) supporting this classification", r"\1 spans found"),
        (r"Evidence (\d+):", r"E\1:"),
    ]
    result = prose
    for pattern, repl in replacements:
        result = re.sub(pattern, repl, result)
    return result


def ablate_nl_separate(prose: str, gt: dict[str, Any], seed: int = 42) -> str:
    """A3: Split related facts apart by interleaving with unrelated sentences."""
    rng = random.Random(seed)
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', prose) if s.strip()]
    if len(sentences) <= 2:
        return prose

    # Interleave: put even-indexed sentences first, then odd-indexed
    evens = sentences[0::2]
    odds = sentences[1::2]
    separated = evens + ["---"] + odds
    return " ".join(separated)


def ablate_nl_indirect(prose: str, seed: int = 42) -> str:
    """A4: Add referential indirection to the prose."""
    rng = random.Random(seed)
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', prose) if s.strip()]

    # Add indirection markers to ~40% of sentences
    n_indirect = max(1, len(sentences) * 2 // 5)
    indices = rng.sample(range(len(sentences)), min(n_indirect, len(sentences)))

    indirection_phrases = [
        "As noted in the information above, ",
        "Referring to the previously stated data, ",
        "Based on the details mentioned earlier, ",
        "In connection with the foregoing, ",
        "With reference to the above, ",
    ]

    for idx in indices:
        phrase = indirection_phrases[idx % len(indirection_phrases)]
        s = sentences[idx]
        # Lowercase the first letter of the original sentence after prepending
        if s and s[0].isupper():
            s = s[0].lower() + s[1:]
        sentences[idx] = phrase + s

    return " ".join(sentences)


def ablate_nl_embed(prose: str, domain: str = "finqa", seed: int = 42) -> str:
    """A5: Pad the prose with domain-plausible filler sentences."""
    rng = random.Random(seed)
    filler_pool = _FINQA_FILLER if domain == "finqa" else _CNLI_FILLER

    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', prose) if s.strip()]

    # Insert filler between every 2 real sentences
    result = []
    filler_idx = 0
    for i, s in enumerate(sentences):
        result.append(s)
        if i % 2 == 1 and filler_idx < len(filler_pool):
            result.append(filler_pool[filler_idx])
            filler_idx += 1

    # Add trailing filler
    for j in range(2):
        if filler_idx + j < len(filler_pool):
            result.append(filler_pool[filler_idx + j])

    return " ".join(result)


def ablate_nl_combined(prose: str, gt: dict[str, Any], seed: int = 42) -> str:
    """A6: Combined — shuffle + obfuscate + separate."""
    # First obfuscate
    text = ablate_nl_obfuscate(prose, seed=seed)
    # Then shuffle
    text = ablate_nl_shuffle(text, seed=seed)
    # Then separate
    text = ablate_nl_separate(text, gt, seed=seed)
    return text


# ---------------------------------------------------------------------------
# Ablation dispatcher
# ---------------------------------------------------------------------------

_JSON_ABLATIONS = {
    "A1": ablate_json_shuffle,
    "A2": ablate_json_obfuscate_keys,
    "A3": ablate_json_separate,
    "A4": ablate_json_indirect,
    "A5": ablate_json_embed,
    "A6": ablate_json_combined,
}

_NL_ABLATIONS = {
    "A1": ablate_nl_shuffle,
    "A2": ablate_nl_obfuscate,
    "A3": ablate_nl_separate,
    "A4": ablate_nl_indirect,
    "A5": ablate_nl_embed,
    "A6": ablate_nl_combined,
}


def generate_ablated_context(
    item: DatasetItem,
    regime: str,
    ablation_level: str,
    seed: int = 42,
) -> str:
    """Generate ablated context for a given item, regime, and ablation level.

    Args:
        item: The original dataset item.
        regime: Base regime (R4, R5, FC_NL).
        ablation_level: One of A1-A6.
        seed: Random seed for deterministic ablation.

    Returns:
        The ablated context string.
    """
    gt = item["ground_truth"]
    domain = item["domain"]

    if regime == "R4":
        fn = _JSON_ABLATIONS[ablation_level]
        if ablation_level in ("A5", "A6"):
            return fn(gt, domain=domain, seed=seed)
        elif ablation_level in ("A3", "A4"):
            return fn(gt, seed=seed)
        else:
            return fn(gt, seed=seed)
    elif regime in ("R5", "FC_NL"):
        # Get the base prose
        if regime == "R5":
            prose = item.get("token_matched_context", "")
        else:
            prose = item.get("format_control_nl", "")

        fn = _NL_ABLATIONS[ablation_level]
        if ablation_level in ("A3", "A6"):
            return fn(prose, gt, seed=seed)
        elif ablation_level == "A5":
            return fn(prose, domain=domain, seed=seed)
        else:
            return fn(prose, seed=seed)
    else:
        raise ValueError(f"Ablation not supported for regime: {regime}")


def generate_ablated_items(
    items: list[DatasetItem],
    regime: str,
    ablation_levels: list[str] | None = None,
    seed: int = 42,
) -> list[tuple[DatasetItem, str, str]]:
    """Generate ablated copies of items for a given regime.

    Returns list of (modified_item, regime, ablation_level) tuples.
    The modified item has its context field replaced with the ablated version
    and its id suffixed with the ablation level.
    """
    if ablation_levels is None:
        ablation_levels = ABLATION_LEVELS

    result = []
    for item in items:
        for level in ablation_levels:
            ablated_context = generate_ablated_context(
                item, regime, level,
                seed=seed + hash(item["id"]) % 10000,
            )
            modified = copy.deepcopy(item)
            modified["id"] = f"{item['id']}_{level}"

            # Store ablated context in the appropriate field
            if regime == "R4":
                # For R4, the context comes from ground_truth via json.dumps.
                # We override by storing the ablated string directly.
                modified["_ablated_context"] = ablated_context
            elif regime == "R5":
                modified["token_matched_context"] = ablated_context
            elif regime == "FC_NL":
                modified["format_control_nl"] = ablated_context

            result.append((modified, regime, level))

    return result


def verify_info_preserved(
    original_gt: dict[str, Any],
    ablated_context: str,
) -> list[str]:
    """Check that key values from the ground truth appear in the ablated text.

    Returns list of missing value descriptions.
    """
    missing = []
    for key, value in original_gt.items():
        if isinstance(value, list):
            for v in value:
                if str(v) not in ablated_context:
                    missing.append(f"{key}:{v}")
        elif isinstance(value, (int, float)):
            if str(value) not in ablated_context:
                missing.append(f"{key}:{value}")
        elif isinstance(value, str) and value not in ablated_context:
            missing.append(f"{key}:{value}")
    return missing
