"""Unit tests for scoring module."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from scoring import (
    score_categorical,
    score_numeric,
    score_list,
    score_field,
    classify_field_error,
    compute_fidelity,
    exact_match,
    parse_answer,
)


# ---------------------------------------------------------------------------
# score_categorical
# ---------------------------------------------------------------------------

class TestScoreCategorical:
    def test_exact(self):
        assert score_categorical("NSTEMI", "NSTEMI") == 1.0

    def test_case_insensitive(self):
        assert score_categorical("nstemi", "NSTEMI") == 1.0

    def test_whitespace(self):
        assert score_categorical("  rising ", "rising") == 1.0

    def test_mismatch(self):
        assert score_categorical("falling", "rising") == 0.0

    def test_none(self):
        assert score_categorical(None, "rising") == 0.0


# ---------------------------------------------------------------------------
# score_numeric
# ---------------------------------------------------------------------------

class TestScoreNumeric:
    def test_exact(self):
        assert score_numeric(0.85, 0.85) == 1.0

    def test_within_tolerance(self):
        assert score_numeric(0.86, 0.85, tolerance=0.05) == 1.0

    def test_outside_tolerance(self):
        assert score_numeric(1.0, 0.85, tolerance=0.05) == 0.0

    def test_string_input(self):
        assert score_numeric("0.85", 0.85) == 1.0

    def test_bad_string(self):
        assert score_numeric("not_a_number", 0.85) == 0.0

    def test_none(self):
        assert score_numeric(None, 0.85) == 0.0

    def test_zero_tolerance(self):
        assert score_numeric(45, 45, tolerance=0.0) == 1.0
        assert score_numeric(44, 45, tolerance=0.0) == 0.0


# ---------------------------------------------------------------------------
# score_list
# ---------------------------------------------------------------------------

class TestScoreList:
    def test_perfect(self):
        assert score_list(["sulfa"], ["sulfa"]) == 1.0

    def test_partial_overlap(self):
        # pred = {a, b}, truth = {b, c} -> intersection = {b}
        # P = 1/2, R = 1/2, F1 = 0.5
        assert score_list(["a", "b"], ["b", "c"]) == 0.5

    def test_disjoint(self):
        assert score_list(["a"], ["b"]) == 0.0

    def test_empty_pred(self):
        assert score_list([], ["a", "b"]) == 0.0

    def test_empty_truth(self):
        assert score_list([], []) == 1.0
        assert score_list(["a"], []) == 0.0

    def test_case_insensitive(self):
        assert score_list(["Sulfa", "PENICILLIN"], ["sulfa", "penicillin"]) == 1.0

    def test_not_a_list(self):
        assert score_list("sulfa", ["sulfa"]) == 0.0

    def test_superset(self):
        # pred = {a, b, c}, truth = {a, b} -> P = 2/3, R = 1.0, F1 = 0.8
        result = score_list(["a", "b", "c"], ["a", "b"])
        assert abs(result - 0.8) < 0.001


# ---------------------------------------------------------------------------
# classify_field_error
# ---------------------------------------------------------------------------

class TestClassifyFieldError:
    def test_missing(self):
        assert classify_field_error(None, 0.0) == "missing"

    def test_incorrect(self):
        assert classify_field_error("wrong", 0.0) == "incorrect"

    def test_partial(self):
        assert classify_field_error(["a"], 0.5) == "partial"

    def test_correct(self):
        assert classify_field_error("right", 1.0) == "correct"


# ---------------------------------------------------------------------------
# compute_fidelity
# ---------------------------------------------------------------------------

class TestComputeFidelity:
    SCHEMA = {"diagnosis": "categorical", "troponin": "numeric", "meds": "list"}
    WEIGHTS = {"diagnosis": 0.5, "troponin": 0.3, "meds": 0.2}
    GT = {"diagnosis": "NSTEMI", "troponin": 0.85, "meds": ["aspirin", "heparin"]}

    def test_perfect(self):
        pred = {"diagnosis": "NSTEMI", "troponin": 0.85, "meds": ["aspirin", "heparin"]}
        rf_u, rf_w, scores, errors = compute_fidelity(
            pred, self.GT, self.SCHEMA, self.WEIGHTS, "clinical"
        )
        assert rf_u == 1.0
        assert rf_w == 1.0
        assert all(e == "correct" for e in errors.values())

    def test_empty(self):
        rf_u, rf_w, scores, errors = compute_fidelity(
            {}, self.GT, self.SCHEMA, self.WEIGHTS, "clinical"
        )
        assert rf_u == 0.0
        assert rf_w == 0.0
        assert all(e == "missing" for e in errors.values())

    def test_partial(self):
        pred = {"diagnosis": "NSTEMI", "troponin": 5.0, "meds": ["aspirin"]}
        rf_u, rf_w, scores, errors = compute_fidelity(
            pred, self.GT, self.SCHEMA, self.WEIGHTS, "clinical"
        )
        assert scores["diagnosis"] == 1.0
        assert scores["troponin"] == 0.0  # way off
        assert 0 < scores["meds"] < 1.0   # partial list match
        assert errors["diagnosis"] == "correct"
        assert errors["troponin"] == "incorrect"
        assert errors["meds"] == "partial"


# ---------------------------------------------------------------------------
# exact_match
# ---------------------------------------------------------------------------

class TestExactMatch:
    def test_match(self):
        assert exact_match("Unfractionated heparin", "unfractionated heparin")

    def test_no_match(self):
        assert not exact_match("Enoxaparin", "Unfractionated heparin")


# ---------------------------------------------------------------------------
# parse_answer
# ---------------------------------------------------------------------------

class TestParseAnswer:
    CHOICES = ["Enoxaparin", "Unfractionated heparin", "Fondaparinux", "Rivaroxaban"]

    def test_letter_prefix(self):
        assert parse_answer("B) Unfractionated heparin", self.CHOICES) == "Unfractionated heparin"

    def test_letter_dot(self):
        assert parse_answer("B. Unfractionated heparin", self.CHOICES) == "Unfractionated heparin"

    def test_substring_match(self):
        assert parse_answer("The answer is Fondaparinux.", self.CHOICES) == "Fondaparinux"

    def test_fallback(self):
        result = parse_answer("I don't know", self.CHOICES)
        assert result == "I don't know"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
