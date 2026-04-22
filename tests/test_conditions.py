"""Tests for experimental conditions and prompt construction."""

from __future__ import annotations
import json
import pytest

from schemas import DatasetItem
from conditions import get_context_for_regime, is_valid_combination
from prompts import build_vanilla_prompt, build_cot_prompt, build_ce_phase1_prompt


@pytest.fixture
def sample_item() -> DatasetItem:
    return DatasetItem(
        id="test_001_base",
        base_id="test_001",
        domain="finqa",
        variant="base",
        context="Revenue was $7.9M in 2019 and $7.5M in 2018.",
        question="What is the revenue growth?",
        schema={"final_answer": "numeric", "operators_used": "list"},
        schema_descriptions={
            "final_answer": "Final numeric answer",
            "operators_used": "Operators in execution order",
        },
        field_weights={"final_answer": 0.6, "operators_used": 0.4},
        ground_truth={"final_answer": 0.053, "operators_used": ["subtract", "divide"]},
        answer="0.053",
        answer_choices=["0.053"],
        gold_evidence=["Revenue was $7.9M in 2019.", "Revenue was $7.5M in 2018."],
        token_matched_context="The revenue grew from 7.5 to 7.9, a change computed by subtraction then division, yielding 0.053.",
        format_control_nl="The final answer is 0.053. The operators used are subtract and divide.",
    )


class TestGetContextForRegime:
    def test_r1_returns_none(self, sample_item):
        assert get_context_for_regime(sample_item, "R1") is None

    def test_r2_returns_raw_context(self, sample_item):
        ctx = get_context_for_regime(sample_item, "R2")
        assert ctx == sample_item["context"]

    def test_r3_returns_evidence(self, sample_item):
        ctx = get_context_for_regime(sample_item, "R3")
        assert "Revenue was $7.9M" in ctx

    def test_r4_returns_json(self, sample_item):
        ctx = get_context_for_regime(sample_item, "R4")
        parsed = json.loads(ctx)
        assert parsed["final_answer"] == 0.053

    def test_r5_returns_token_matched(self, sample_item):
        ctx = get_context_for_regime(sample_item, "R5")
        assert "0.053" in ctx

    def test_fc_nl_returns_prose(self, sample_item):
        ctx = get_context_for_regime(sample_item, "FC_NL")
        assert "0.053" in ctx


class TestValidCombinations:
    def test_r1_vanilla_valid(self):
        assert is_valid_combination("R1", "vanilla") is True

    def test_r1_ce_invalid(self):
        assert is_valid_combination("R1", "ce") is False

    def test_r2_retrieval_valid(self):
        assert is_valid_combination("R2", "retrieval") is True

    def test_r4_ce_invalid(self):
        assert is_valid_combination("R4", "ce") is False

    def test_r3_cot_valid(self):
        assert is_valid_combination("R3", "cot") is True


class TestPromptBuilders:
    def test_vanilla_r1_no_context(self, sample_item):
        prompt = build_vanilla_prompt(sample_item, "R1")
        assert "existing knowledge" in prompt
        assert sample_item["context"] not in prompt

    def test_vanilla_r2_has_context(self, sample_item):
        prompt = build_vanilla_prompt(sample_item, "R2")
        assert sample_item["context"] in prompt

    def test_cot_has_step_by_step(self, sample_item):
        prompt = build_cot_prompt(sample_item, "R2")
        assert "step by step" in prompt.lower()
        assert "ANSWER:" in prompt

    def test_ce_phase1_has_schema(self, sample_item):
        prompt = build_ce_phase1_prompt(sample_item, "R2")
        assert "final_answer" in prompt
        assert "JSON" in prompt

    def test_vanilla_r4_has_structured_state(self, sample_item):
        prompt = build_vanilla_prompt(sample_item, "R4")
        assert "0.053" in prompt
