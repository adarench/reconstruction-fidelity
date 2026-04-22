"""Dataset generation and validation."""

from __future__ import annotations
from typing import Any

from schemas import DatasetItem
from datasets.finqa import generate as gen_finqa
from datasets.contract_nli import generate as gen_contract_nli


def generate_all(
    max_per_split: int | None = None,
) -> list[DatasetItem]:
    """Generate the full benchmark suite across all domains."""
    dataset = gen_finqa(max_per_split=max_per_split) + gen_contract_nli(max_per_split=max_per_split)
    validate_dataset(dataset)
    return dataset


def validate_dataset(dataset: list[DatasetItem]) -> None:
    """Validate structural invariants across all dataset items."""
    ids = set()
    for item in dataset:
        # No duplicate IDs
        assert item["id"] not in ids, f"Duplicate ID: {item['id']}"
        ids.add(item["id"])

        # ground_truth keys match schema keys
        assert set(item["ground_truth"].keys()) == set(item["schema"].keys()), (
            f"Schema/ground_truth key mismatch in {item['id']}: "
            f"schema={set(item['schema'].keys())} gt={set(item['ground_truth'].keys())}"
        )

        # field_weights keys match schema keys
        assert set(item["field_weights"].keys()) == set(item["schema"].keys()), (
            f"Schema/field_weights key mismatch in {item['id']}"
        )

        # field_weights sum to ~1.0
        w_sum = sum(item["field_weights"].values())
        assert abs(w_sum - 1.0) < 0.01, (
            f"field_weights sum to {w_sum} in {item['id']}"
        )

        # answer is in answer_choices
        assert item["answer"] in item["answer_choices"], (
            f"Answer '{item['answer']}' not in choices for {item['id']}"
        )

        # schema_descriptions keys match schema keys
        assert set(item["schema_descriptions"].keys()) == set(item["schema"].keys()), (
            f"Schema/descriptions key mismatch in {item['id']}"
        )

        # schema types are valid
        for field, ftype in item["schema"].items():
            assert ftype in ("categorical", "numeric", "list"), (
                f"Invalid type '{ftype}' for field '{field}' in {item['id']}"
            )
