"""Tests for FinQA dataset loading and S* extraction."""

from __future__ import annotations
import pytest

from datasets.finqa import (
    str_to_num,
    _tokenize_program,
    parse_and_execute_program,
    build_structured_state,
    flatten_state,
    table_to_markdown,
    build_context,
    extract_gold_evidence,
    _source_key,
)
from schemas import FinQAOperator, SourceType


# ---------------------------------------------------------------------------
# str_to_num
# ---------------------------------------------------------------------------

class TestStrToNum:
    def test_plain_integer(self):
        assert str_to_num("42") == 42.0

    def test_plain_float(self):
        assert str_to_num("7.5") == 7.5

    def test_dollar_sign(self):
        assert str_to_num("$1,234.56") == 1234.56

    def test_percentage(self):
        assert str_to_num("7.9%") == 7.9  # Raw value, not 0.079

    def test_negative_parens(self):
        assert str_to_num("(123)") == -123.0

    def test_negative_parens_with_dollar(self):
        assert str_to_num("($1,234)") == -1234.0

    def test_commas(self):
        assert str_to_num("1,000,000") == 1000000.0

    def test_na(self):
        assert str_to_num("n/a") is None

    def test_dash(self):
        assert str_to_num("-") is None

    def test_empty(self):
        assert str_to_num("") is None

    def test_none(self):
        assert str_to_num(None) is None

    def test_whitespace(self):
        assert str_to_num("  42  ") == 42.0


# ---------------------------------------------------------------------------
# Program tokenization
# ---------------------------------------------------------------------------

class TestTokenizeProgram:
    def test_single_step(self):
        result = _tokenize_program("subtract(7.9, 7.5)")
        assert result == [["subtract", "7.9", "7.5"]]

    def test_two_steps(self):
        result = _tokenize_program("subtract(7.9, 7.5), divide(#0, 7.5)")
        assert len(result) == 2
        assert result[0] == ["subtract", "7.9", "7.5"]
        assert result[1] == ["divide", "#0", "7.5"]

    def test_three_steps_with_constant(self):
        result = _tokenize_program("subtract(1.5, 1.2), divide(#0, 1.2), multiply(#1, const_100)")
        assert len(result) == 3
        assert result[2] == ["multiply", "#1", "const_100"]

    def test_empty_string(self):
        assert _tokenize_program("") == []


# ---------------------------------------------------------------------------
# Program execution
# ---------------------------------------------------------------------------

class TestParseAndExecute:
    @pytest.fixture
    def simple_table(self):
        return [
            ["year", "revenue", "growth"],
            ["2019", "7.9", "5.2"],
            ["2018", "7.5", "4.8"],
        ]

    @pytest.fixture
    def simple_gold_inds(self):
        return {
            "table_1": "2019: 7.9, 5.2",
            "table_2": "2018: 7.5, 4.8",
        }

    def test_single_subtract(self, simple_table, simple_gold_inds):
        steps = parse_and_execute_program(
            "subtract(7.9, 7.5)",
            simple_table, [], [], simple_gold_inds,
        )
        assert len(steps) == 1
        assert steps[0].operator == FinQAOperator.SUBTRACT
        assert abs(steps[0].result - 0.4) < 1e-4

    def test_two_step(self, simple_table, simple_gold_inds):
        steps = parse_and_execute_program(
            "subtract(7.9, 7.5), divide(#0, 7.5)",
            simple_table, [], [], simple_gold_inds,
        )
        assert len(steps) == 2
        expected = (7.9 - 7.5) / 7.5
        assert abs(steps[1].result - round(expected, 5)) < 1e-4

    def test_with_constant(self, simple_table, simple_gold_inds):
        steps = parse_and_execute_program(
            "subtract(7.9, 7.5), divide(#0, 7.5), multiply(#1, const_100)",
            simple_table, [], [], simple_gold_inds,
        )
        assert len(steps) == 3
        expected = ((7.9 - 7.5) / 7.5) * 100
        assert abs(steps[2].result - round(expected, 5)) < 1e-2

    def test_intermediate_references_resolve(self, simple_table, simple_gold_inds):
        steps = parse_and_execute_program(
            "add(7.9, 7.5), multiply(#0, const_2)",
            simple_table, [], [], simple_gold_inds,
        )
        assert abs(steps[0].result - 15.4) < 1e-4
        assert abs(steps[1].result - 30.8) < 1e-4


# ---------------------------------------------------------------------------
# S* construction and flattening
# ---------------------------------------------------------------------------

class TestFlatten:
    def test_weight_sum(self):
        """Field weights must sum to ~1.0."""
        from schemas import OperandSource, ProgramStep

        op1 = OperandSource(SourceType.TABLE, "7.9", 7.9, table_row=1, table_col=1)
        op2 = OperandSource(SourceType.TABLE, "7.5", 7.5, table_row=2, table_col=1)
        step = ProgramStep(0, FinQAOperator.SUBTRACT, op1, op2, 0.4, "#0")

        state = build_structured_state(
            "test", "What is the difference?",
            [step], {"table_1": "row1", "table_2": "row2"}, 0.4,
        )
        gt, schema, descs, weights = flatten_state(state)

        assert abs(sum(weights.values()) - 1.0) < 0.01
        assert set(gt.keys()) == set(schema.keys()) == set(weights.keys())

    def test_schema_types_valid(self):
        from schemas import OperandSource, ProgramStep

        op1 = OperandSource(SourceType.CONSTANT, "const_100", 100.0, constant_name="const_100")
        op2 = OperandSource(SourceType.TABLE, "5.0", 5.0, table_row=1, table_col=1)
        step = ProgramStep(0, FinQAOperator.MULTIPLY, op1, op2, 500.0, "#0")

        state = build_structured_state("test", "Q?", [step], {}, 500.0)
        gt, schema, descs, weights = flatten_state(state)

        for ftype in schema.values():
            assert ftype in ("categorical", "numeric", "list")


# ---------------------------------------------------------------------------
# Context and evidence helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_table_to_markdown(self):
        table = [["A", "B"], ["1", "2"], ["3", "4"]]
        md = table_to_markdown(table)
        assert "| A | B |" in md
        assert "| 1 | 2 |" in md

    def test_build_context(self):
        ctx = build_context(["Intro."], [["A", "B"], ["1", "2"]], ["Conclusion."])
        assert "Intro." in ctx
        assert "Conclusion." in ctx
        assert "| A | B |" in ctx

    def test_extract_gold_evidence_text(self):
        gold_inds = {"text_0": "Revenue was $7.9M.", "text_2": "Growth was 5%."}
        table = [["year", "val"]]
        evidence = extract_gold_evidence(gold_inds, table)
        assert len(evidence) == 2
        assert "Revenue was $7.9M." in evidence

    def test_extract_gold_evidence_table(self):
        gold_inds = {"table_1": "row data"}
        table = [["year", "rev"], ["2019", "7.9"]]
        evidence = extract_gold_evidence(gold_inds, table)
        assert len(evidence) == 1
        assert "year: 2019" in evidence[0]
