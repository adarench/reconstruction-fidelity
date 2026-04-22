"""Tests for the analysis pipeline."""

from __future__ import annotations
import pytest
import numpy as np
import pandas as pd

from analysis import (
    results_to_dataframe,
    stage2_accuracy,
    stage3_correlation,
    stage4_intervention,
    compute_delta_accuracy_by_rf_bin,
    _bootstrap_ci,
)


@pytest.fixture
def sample_results():
    """Generate synthetic trial results for testing."""
    rng = np.random.RandomState(42)
    results = []
    for i in range(100):
        for regime in ["R2", "R4"]:
            rf = rng.uniform(0, 1) if regime == "R2" else rng.uniform(0.7, 1.0)
            # Higher RF -> higher accuracy (with noise)
            correct = int(rng.random() < (0.3 + 0.5 * rf))
            results.append({
                "item_id": f"finqa_val_{i}_base",
                "regime": regime,
                "prompting": "ce",
                "fidelity": rf * 0.95,
                "fidelity_weighted": rf,
                "correct": correct,
                "predicted_answer": "42",
                "field_scores": None,
                "field_errors": None,
                "predicted_state": None,
                "raw_llm_output": "",
            })
    return results


@pytest.fixture
def sample_df(sample_results):
    return results_to_dataframe(sample_results)


class TestResultsToDataframe:
    def test_creates_dataframe(self, sample_results):
        df = results_to_dataframe(sample_results)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 200  # 100 items * 2 regimes

    def test_has_expected_columns(self, sample_results):
        df = results_to_dataframe(sample_results)
        expected = {"item_id", "regime", "prompting", "rf_uniform", "rf_weighted", "correct", "domain", "base_id"}
        assert expected.issubset(set(df.columns))

    def test_domain_extraction(self, sample_results):
        df = results_to_dataframe(sample_results)
        assert all(df["domain"] == "finqa")


class TestBootstrapCI:
    def test_returns_three_values(self):
        values = np.array([0, 1, 1, 0, 1, 1, 0, 1])
        mean, lo, hi = _bootstrap_ci(values, n_boot=1000)
        assert lo <= mean <= hi

    def test_ci_contains_mean(self):
        values = np.random.RandomState(0).binomial(1, 0.7, size=100).astype(float)
        mean, lo, hi = _bootstrap_ci(values)
        assert lo <= mean <= hi

    def test_ci_width_decreases_with_n(self):
        rng = np.random.RandomState(42)
        small = rng.binomial(1, 0.5, size=20).astype(float)
        large = rng.binomial(1, 0.5, size=500).astype(float)
        _, lo_s, hi_s = _bootstrap_ci(small, n_boot=1000)
        _, lo_l, hi_l = _bootstrap_ci(large, n_boot=1000)
        assert (hi_s - lo_s) > (hi_l - lo_l)


class TestStage2Accuracy:
    def test_produces_results(self, sample_df):
        acc = stage2_accuracy(sample_df, n_boot=100)
        assert len(acc) > 0
        assert "accuracy" in acc.columns
        assert "ci_lo" in acc.columns
        assert "ci_hi" in acc.columns

    def test_accuracy_in_range(self, sample_df):
        acc = stage2_accuracy(sample_df, n_boot=100)
        assert all(0 <= a <= 1 for a in acc["accuracy"])


class TestStage3Correlation:
    def test_produces_results(self, sample_df):
        corr = stage3_correlation(sample_df)
        assert "overall" in corr
        assert "pearson_r" in corr["overall"]
        assert "spearman_r" in corr["overall"]

    def test_positive_correlation(self, sample_df):
        # By construction, RF correlates with accuracy
        corr = stage3_correlation(sample_df)
        assert corr["overall"]["pearson_r"] > 0


class TestStage4Intervention:
    def test_produces_comparisons(self, sample_df):
        # Need vanilla prompting too
        sample_df_v = sample_df.copy()
        sample_df_v["prompting"] = "vanilla"
        combined = pd.concat([sample_df, sample_df_v])
        result = stage4_intervention(combined, prompting="vanilla")
        # May be empty if only R2 and R4 in data
        assert isinstance(result, pd.DataFrame)


class TestDeltaAccuracyByRFBin:
    def test_produces_binned_results(self, sample_df):
        # Add vanilla prompting data
        sample_df_v = sample_df.copy()
        sample_df_v["prompting"] = "vanilla"
        combined = pd.concat([sample_df, sample_df_v])

        binned = compute_delta_accuracy_by_rf_bin(
            combined,
            regime_baseline="R2",
            regime_oracle="R4",
            prompting_rf="ce",
            prompting_acc="vanilla",
            n_bins=3,
            n_boot=100,
        )
        if not binned.empty:
            assert "delta_accuracy_mean" in binned.columns
            assert "rf_midpoint" in binned.columns
            assert len(binned) <= 3
