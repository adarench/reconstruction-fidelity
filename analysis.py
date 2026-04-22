"""Six-stage analysis pipeline.

Stage 1: RF measurement per example
Stage 2: Accuracy per regime (with bootstrap CIs)
Stage 3: RF vs accuracy correlation (descriptive)
Stage 4: Controlled intervention analysis (paired comparisons)
Stage 5: Mediation analysis (Baron-Kenny)
Stage 6: Distractor sensitivity
+ Key plot: E[DeltaAccuracy | RF bin]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    """Convert trial results to a DataFrame for analysis."""
    rows = []
    for r in results:
        rows.append({
            "item_id": r["item_id"],
            "regime": r["regime"],
            "prompting": r["prompting"],
            "rf_uniform": r.get("fidelity"),
            "rf_weighted": r.get("fidelity_weighted"),
            "correct": int(r.get("correct", False)),
            "predicted_answer": r.get("predicted_answer", ""),
            # Extract domain from item_id prefix
            "domain": "finqa" if r["item_id"].startswith("finqa") else "contract_nli",
            # Extract base_id by removing variant suffix
            "base_id": "_".join(r["item_id"].rsplit("_", 1)[:-1]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stage 1: RF Measurement
# ---------------------------------------------------------------------------

def stage1_rf_measurement(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize RF scores per (regime, prompting, domain)."""
    rf_df = df[df["rf_weighted"].notna()].copy()
    if rf_df.empty:
        logger.warning("No RF measurements available")
        return pd.DataFrame()

    summary = rf_df.groupby(["domain", "regime", "prompting"]).agg(
        rf_mean=("rf_weighted", "mean"),
        rf_std=("rf_weighted", "std"),
        rf_median=("rf_weighted", "median"),
        count=("rf_weighted", "count"),
    ).reset_index()

    return summary


# ---------------------------------------------------------------------------
# Stage 2: Accuracy per regime (bootstrap CI)
# ---------------------------------------------------------------------------

def _bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and bootstrap percentile CI."""
    rng = np.random.RandomState(seed)
    mean = values.mean()
    boot_means = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    lo = np.percentile(boot_means, 100 * alpha)
    hi = np.percentile(boot_means, 100 * (1 - alpha))
    return mean, lo, hi


def stage2_accuracy(
    df: pd.DataFrame,
    n_boot: int | None = None,
) -> pd.DataFrame:
    """Compute accuracy per (regime, prompting, domain) with bootstrap CIs."""
    if n_boot is None:
        n_boot = config.BOOTSTRAP_N

    rows = []
    for (domain, regime, prompting), group in df.groupby(["domain", "regime", "prompting"]):
        values = group["correct"].values.astype(float)
        mean, ci_lo, ci_hi = _bootstrap_ci(values, n_boot=n_boot)
        rows.append({
            "domain": domain,
            "regime": regime,
            "prompting": prompting,
            "accuracy": mean,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "n": len(values),
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stage 3: RF vs accuracy correlation (descriptive)
# ---------------------------------------------------------------------------

def stage3_correlation(df: pd.DataFrame) -> dict[str, Any]:
    """Compute RF vs accuracy correlations with logistic regression and AUC."""
    rf_df = df[df["rf_weighted"].notna()].copy()
    if len(rf_df) < 10:
        return {"error": "Insufficient RF data for correlation analysis"}

    results = {}

    # Overall correlation
    pearson_r, pearson_p = stats.pearsonr(rf_df["rf_weighted"], rf_df["correct"])
    spearman_r, spearman_p = stats.spearmanr(rf_df["rf_weighted"], rf_df["correct"])
    # Point-biserial (equivalent to Pearson for binary Y, but semantically clearer)
    pb_r, pb_p = stats.pointbiserialr(rf_df["correct"], rf_df["rf_weighted"])
    results["overall"] = {
        "pearson_r": pearson_r, "pearson_p": pearson_p,
        "spearman_r": spearman_r, "spearman_p": spearman_p,
        "point_biserial_r": pb_r, "point_biserial_p": pb_p,
        "n": len(rf_df),
    }

    # Logistic regression: P(correct) ~ RF_weighted
    try:
        import statsmodels.api as sm
        from sklearn.metrics import roc_auc_score

        X = sm.add_constant(rf_df["rf_weighted"])
        Y = rf_df["correct"].astype(float)
        logit = sm.Logit(Y, X).fit(disp=0)
        y_pred = logit.predict(X)
        auc = roc_auc_score(Y, y_pred)
        results["logistic_regression"] = {
            "coef_rf": logit.params.iloc[-1],
            "coef_intercept": logit.params.iloc[0],
            "p_value_rf": logit.pvalues.iloc[-1],
            "pseudo_r2": logit.prsquared,
            "auc": auc,
            "n": len(rf_df),
        }
    except Exception as e:
        results["logistic_regression"] = {"error": str(e)}

    # Per-domain
    for domain, dg in rf_df.groupby("domain"):
        if len(dg) < 10:
            continue
        pr, pp = stats.pearsonr(dg["rf_weighted"], dg["correct"])
        sr, sp = stats.spearmanr(dg["rf_weighted"], dg["correct"])
        results[domain] = {
            "pearson_r": pr, "pearson_p": pp,
            "spearman_r": sr, "spearman_p": sp,
            "n": len(dg),
        }

    # Per-regime (within-regime variance)
    for regime, rg in rf_df.groupby("regime"):
        if len(rg) < 10:
            continue
        pr, pp = stats.pearsonr(rg["rf_weighted"], rg["correct"])
        results[f"regime_{regime}"] = {
            "pearson_r": pr, "pearson_p": pp,
            "n": len(rg),
        }

    return results


# ---------------------------------------------------------------------------
# Stage 3b: RF vs Accuracy bucket analysis
# ---------------------------------------------------------------------------

_RF_BIN_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
_RF_BIN_LABELS = ["[0.0, 0.2)", "[0.2, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]


def rf_accuracy_by_bucket(
    df: pd.DataFrame,
    n_boot: int | None = None,
) -> pd.DataFrame:
    """Compute accuracy per RF bucket with bootstrap CIs.

    Uses equal-width bins on rf_weighted for CE trials.
    """
    if n_boot is None:
        n_boot = config.BOOTSTRAP_N

    rf_df = df[df["rf_weighted"].notna()].copy()
    if rf_df.empty:
        return pd.DataFrame()

    rf_df["rf_bucket"] = pd.cut(
        rf_df["rf_weighted"],
        bins=_RF_BIN_EDGES,
        labels=_RF_BIN_LABELS,
        include_lowest=True,
        right=False,
    )

    rows = []
    for keys, group in rf_df.groupby(["rf_bucket", "domain"], observed=True):
        bucket, domain = keys
        values = group["correct"].values.astype(float)
        if len(values) < 3:
            continue
        mean, ci_lo, ci_hi = _bootstrap_ci(values, n_boot=n_boot)
        rows.append({
            "rf_bucket": str(bucket),
            "domain": domain,
            "accuracy": mean,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "rf_mean": group["rf_weighted"].mean(),
            "n": len(values),
        })

    # Also compute overall (all domains)
    for bucket, group in rf_df.groupby("rf_bucket", observed=True):
        values = group["correct"].values.astype(float)
        if len(values) < 3:
            continue
        mean, ci_lo, ci_hi = _bootstrap_ci(values, n_boot=n_boot)
        rows.append({
            "rf_bucket": str(bucket),
            "domain": "all",
            "accuracy": mean,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "rf_mean": group["rf_weighted"].mean(),
            "n": len(values),
        })

    return pd.DataFrame(rows)


def rf_accuracy_calibration(df: pd.DataFrame) -> dict[str, Any]:
    """Compute accuracy for low/medium/high RF groups with summary statistics."""
    rf_df = df[df["rf_weighted"].notna()].copy()
    if rf_df.empty:
        return {"error": "No RF data available"}

    thresholds = {"low": (0.0, 0.33), "medium": (0.33, 0.66), "high": (0.66, 1.01)}
    results = {}

    for label, (lo, hi) in thresholds.items():
        mask = (rf_df["rf_weighted"] >= lo) & (rf_df["rf_weighted"] < hi)
        group = rf_df[mask]
        if len(group) == 0:
            continue
        results[label] = {
            "accuracy": group["correct"].mean(),
            "rf_mean": group["rf_weighted"].mean(),
            "n": len(group),
        }
        # Per-domain
        for domain, dg in group.groupby("domain"):
            results[f"{label}_{domain}"] = {
                "accuracy": dg["correct"].mean(),
                "rf_mean": dg["rf_weighted"].mean(),
                "n": len(dg),
            }

    # Overall summary
    if "low" in results and "high" in results:
        results["accuracy_gap_high_minus_low"] = (
            results["high"]["accuracy"] - results["low"]["accuracy"]
        )

    return results


def plot_rf_vs_accuracy_buckets(
    bucket_df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """Bar chart of accuracy per RF bucket, faceted by domain."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    all_df = bucket_df[bucket_df["domain"] == "all"]
    domains = [d for d in bucket_df["domain"].unique() if d != "all"]

    n_panels = 1 + len(domains)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5), sharey=True)
    if n_panels == 1:
        axes = [axes]

    def _plot_bars(ax, sub_df, title):
        if sub_df.empty:
            ax.set_title(title)
            return
        x = range(len(sub_df))
        yerr_lo = sub_df["accuracy"].values - sub_df["ci_lo"].values
        yerr_hi = sub_df["ci_hi"].values - sub_df["accuracy"].values
        bars = ax.bar(x, sub_df["accuracy"], yerr=[yerr_lo, yerr_hi],
                      capsize=4, color="#4C72B0", edgecolor="black", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(sub_df["rf_bucket"], rotation=30, ha="right", fontsize=9)
        ax.set_xlabel("RF Bucket", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, 1.15)
        for i, row in enumerate(sub_df.itertuples()):
            ax.annotate(f"n={row.n}", (i, row.accuracy),
                        textcoords="offset points", xytext=(0, 12),
                        fontsize=8, ha="center")

    _plot_bars(axes[0], all_df, "All Domains")
    axes[0].set_ylabel("Accuracy", fontsize=11)
    for ax_i, domain in enumerate(sorted(domains), 1):
        dom_df = bucket_df[bucket_df["domain"] == domain]
        _plot_bars(axes[ax_i], dom_df, domain)

    fig.suptitle("Answer Accuracy by Reconstruction Fidelity Bucket", fontsize=14, y=1.02)
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)
    plt.close()


def plot_rf_accuracy_scatter(
    df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """Jittered scatter of RF vs correct with logistic regression overlay."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    rf_df = df[df["rf_weighted"].notna()].copy()
    if rf_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    # Jitter binary y for visibility
    rng = np.random.RandomState(42)
    jitter = rng.uniform(-0.03, 0.03, size=len(rf_df))
    y_jittered = rf_df["correct"].values.astype(float) + jitter

    # Color by regime
    regimes = sorted(rf_df["regime"].unique())
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(regimes), 3)))
    regime_color = {r: colors[i] for i, r in enumerate(regimes)}

    for regime in regimes:
        mask = rf_df["regime"] == regime
        ax.scatter(
            rf_df.loc[mask, "rf_weighted"], y_jittered[mask.values],
            alpha=0.3, s=15, label=regime,
            color=regime_color[regime], edgecolors="none",
        )

    # Logistic regression curve overlay
    try:
        from sklearn.linear_model import LogisticRegression
        X = rf_df["rf_weighted"].values.reshape(-1, 1)
        Y = rf_df["correct"].values.astype(int)
        lr = LogisticRegression(random_state=42).fit(X, Y)
        x_line = np.linspace(0, 1, 200).reshape(-1, 1)
        y_line = lr.predict_proba(x_line)[:, 1]
        ax.plot(x_line, y_line, "k-", linewidth=2.5, label="Logistic fit", zorder=5)
    except Exception:
        pass

    ax.set_xlabel("Reconstruction Fidelity (RF weighted)", fontsize=12)
    ax.set_ylabel("Correct (jittered)", fontsize=12)
    ax.set_title("RF vs Answer Correctness", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.15, 1.15)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)
    plt.close()


# ---------------------------------------------------------------------------
# Stage 4: Controlled intervention analysis
# ---------------------------------------------------------------------------

def _mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, Any]:
    """McNemar's test for paired binary outcomes."""
    # b = changed from correct to incorrect (a=1, b=0)
    # c = changed from incorrect to correct (a=0, b=1)
    b = int(((correct_a == 1) & (correct_b == 0)).sum())
    c = int(((correct_a == 0) & (correct_b == 1)).sum())
    n = b + c

    if n == 0:
        return {"statistic": 0, "p_value": 1.0, "b": b, "c": c}

    # McNemar with continuity correction
    statistic = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - stats.chi2.cdf(statistic, df=1)

    # Cohen's h effect size
    p1 = correct_a.mean()
    p2 = correct_b.mean()
    h = 2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1))

    return {
        "statistic": statistic,
        "p_value": p_value,
        "b": b, "c": c,
        "cohens_h": h,
        "accuracy_a": p1,
        "accuracy_b": p2,
        "delta_accuracy": p2 - p1,
    }


REGIME_COMPARISONS = [
    ("R1", "R2", "effect of context"),
    ("R2", "R3", "effect of removing distractors"),
    ("R3", "R4", "effect of structuring"),
    ("R4", "R5", "format effect (JSON vs token-matched NL)"),
    ("R2", "R4", "full structuring benefit"),
    ("R4", "FC_NL", "format effect (JSON vs unconstrained NL)"),
]


def stage4_intervention(
    df: pd.DataFrame,
    prompting: str = "vanilla",
) -> pd.DataFrame:
    """Paired comparisons between regimes using McNemar's test."""
    rows = []

    for regime_a, regime_b, description in REGIME_COMPARISONS:
        for domain in df["domain"].unique():
            df_a = df[(df["regime"] == regime_a) & (df["prompting"] == prompting) & (df["domain"] == domain)]
            df_b = df[(df["regime"] == regime_b) & (df["prompting"] == prompting) & (df["domain"] == domain)]

            # Match on base_id
            merged = pd.merge(
                df_a[["base_id", "correct"]].rename(columns={"correct": "correct_a"}),
                df_b[["base_id", "correct"]].rename(columns={"correct": "correct_b"}),
                on="base_id",
                how="inner",
            )

            if len(merged) < 10:
                continue

            result = _mcnemar_test(
                merged["correct_a"].values.astype(float),
                merged["correct_b"].values.astype(float),
            )
            rows.append({
                "domain": domain,
                "regime_a": regime_a,
                "regime_b": regime_b,
                "description": description,
                "prompting": prompting,
                "n_paired": len(merged),
                **result,
            })

    result_df = pd.DataFrame(rows)

    # FDR correction
    if len(result_df) > 0 and "p_value" in result_df.columns:
        from statsmodels.stats.multitest import multipletests
        reject, pvals_corrected, _, _ = multipletests(
            result_df["p_value"], alpha=config.FDR_Q, method="fdr_bh"
        )
        result_df["p_value_fdr"] = pvals_corrected
        result_df["significant_fdr"] = reject

    return result_df


# ---------------------------------------------------------------------------
# Stage 5: Mediation analysis (Baron-Kenny)
# ---------------------------------------------------------------------------

def stage5_mediation(
    df: pd.DataFrame,
    regime_a: str = "R2",
    regime_b: str = "R4",
    prompting: str = "ce",
    n_boot: int | None = None,
) -> dict[str, Any]:
    """Baron-Kenny mediation analysis.

    Tests whether RF mediates the effect of regime on accuracy.
    X = regime (binary: 0=regime_a, 1=regime_b)
    M = RF_weighted
    Y = correct (binary)
    """
    if n_boot is None:
        n_boot = config.BOOTSTRAP_N

    import statsmodels.api as sm

    # Filter to relevant data
    med_df = df[
        (df["regime"].isin([regime_a, regime_b])) &
        (df["prompting"] == prompting) &
        (df["rf_weighted"].notna())
    ].copy()

    if len(med_df) < 20:
        return {"error": f"Insufficient data for mediation: {len(med_df)} rows"}

    med_df["X"] = (med_df["regime"] == regime_b).astype(int)
    med_df["M"] = med_df["rf_weighted"]
    med_df["Y"] = med_df["correct"].astype(float)

    results = {}

    # Path c: Y ~ X (total effect)
    X_c = sm.add_constant(med_df["X"])
    try:
        model_c = sm.Logit(med_df["Y"], X_c).fit(disp=0)
        results["path_c"] = {
            "coef": model_c.params.iloc[-1],
            "p_value": model_c.pvalues.iloc[-1],
        }
    except Exception as e:
        results["path_c"] = {"error": str(e)}

    # Path a: M ~ X (does regime predict RF?)
    X_a = sm.add_constant(med_df["X"])
    try:
        model_a = sm.OLS(med_df["M"], X_a).fit()
        results["path_a"] = {
            "coef": model_a.params.iloc[-1],
            "p_value": model_a.pvalues.iloc[-1],
        }
    except Exception as e:
        results["path_a"] = {"error": str(e)}

    # Path b + c': Y ~ X + M (does RF predict accuracy controlling for regime?)
    XM = sm.add_constant(med_df[["X", "M"]])
    try:
        model_bc = sm.Logit(med_df["Y"], XM).fit(disp=0)
        results["path_b"] = {
            "coef": model_bc.params["M"],
            "p_value": model_bc.pvalues["M"],
        }
        results["path_c_prime"] = {
            "coef": model_bc.params["X"],
            "p_value": model_bc.pvalues["X"],
        }
    except Exception as e:
        results["path_b"] = {"error": str(e)}
        results["path_c_prime"] = {"error": str(e)}

    # Bootstrap indirect effect (a * b)
    a_coef = results.get("path_a", {}).get("coef")
    b_coef = results.get("path_b", {}).get("coef")

    if a_coef is not None and b_coef is not None:
        rng = np.random.RandomState(config.SEED)
        indirect_effects = []

        for _ in range(n_boot):
            boot_idx = rng.choice(len(med_df), size=len(med_df), replace=True)
            boot_df = med_df.iloc[boot_idx]

            try:
                X_a_boot = sm.add_constant(boot_df["X"])
                a_boot = sm.OLS(boot_df["M"], X_a_boot).fit().params.iloc[-1]

                XM_boot = sm.add_constant(boot_df[["X", "M"]])
                b_boot = sm.Logit(boot_df["Y"], XM_boot).fit(disp=0).params["M"]

                indirect_effects.append(a_boot * b_boot)
            except Exception:
                continue

        if indirect_effects:
            indirect_arr = np.array(indirect_effects)
            alpha = (1 - config.CONFIDENCE_LEVEL) / 2
            results["indirect_effect"] = {
                "mean": indirect_arr.mean(),
                "ci_lo": np.percentile(indirect_arr, 100 * alpha),
                "ci_hi": np.percentile(indirect_arr, 100 * (1 - alpha)),
                "n_boot_successful": len(indirect_effects),
            }

            # Proportion mediated
            c_coef = results.get("path_c", {}).get("coef")
            if c_coef and abs(c_coef) > 1e-8:
                results["proportion_mediated"] = indirect_arr.mean() / c_coef

    results["n"] = len(med_df)
    results["regime_a"] = regime_a
    results["regime_b"] = regime_b
    return results


# ---------------------------------------------------------------------------
# Stage 6: Distractor sensitivity
# ---------------------------------------------------------------------------

def stage6_distractor_sensitivity(
    df: pd.DataFrame,
    noise_col: str = "variant",
) -> pd.DataFrame:
    """Analyze RF and accuracy degradation across noise variants.

    Note: For systematic noise-level analysis, items need a noise_level field.
    This basic version compares base vs noisy vs reordered variants.
    """
    rows = []

    for (domain, prompting, regime), group in df.groupby(["domain", "prompting", "regime"]):
        for variant, vg in group.groupby(noise_col):
            mean_acc = vg["correct"].mean()
            rf_vals = vg["rf_weighted"].dropna()
            mean_rf = rf_vals.mean() if len(rf_vals) > 0 else None

            rows.append({
                "domain": domain,
                "prompting": prompting,
                "regime": regime,
                "variant": variant,
                "accuracy": mean_acc,
                "rf_mean": mean_rf,
                "n": len(vg),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Key Plot: E[DeltaAccuracy | RF bin]
# ---------------------------------------------------------------------------

def compute_delta_accuracy_by_rf_bin(
    df: pd.DataFrame,
    regime_baseline: str = "R2",
    regime_oracle: str = "R4",
    prompting_rf: str = "ce",
    prompting_acc: str = "vanilla",
    n_bins: int = 5,
    n_boot: int | None = None,
) -> pd.DataFrame:
    """Compute E[DeltaAccuracy | RF bin].

    For each item:
      DeltaAccuracy = accuracy(regime_oracle) - accuracy(regime_baseline)
    RF is measured under (regime_baseline, prompting_rf).

    Args:
        df: Full results DataFrame.
        regime_baseline: Baseline regime for DeltaAccuracy.
        regime_oracle: Oracle regime for DeltaAccuracy.
        prompting_rf: Prompting used to measure RF.
        prompting_acc: Prompting used for accuracy comparison.
        n_bins: Number of RF bins.
        n_boot: Bootstrap iterations for CIs.
    """
    if n_boot is None:
        n_boot = config.BOOTSTRAP_N

    # Get RF measurements (under CE prompting on baseline regime)
    rf_df = df[
        (df["regime"] == regime_baseline) &
        (df["prompting"] == prompting_rf) &
        (df["rf_weighted"].notna())
    ][["base_id", "domain", "rf_weighted"]].copy()

    # Get accuracy under baseline
    acc_base = df[
        (df["regime"] == regime_baseline) &
        (df["prompting"] == prompting_acc)
    ][["base_id", "correct"]].rename(columns={"correct": "correct_base"})

    # Get accuracy under oracle
    acc_oracle = df[
        (df["regime"] == regime_oracle) &
        (df["prompting"] == prompting_acc)
    ][["base_id", "correct"]].rename(columns={"correct": "correct_oracle"})

    # Merge
    merged = rf_df.merge(acc_base, on="base_id").merge(acc_oracle, on="base_id")
    if len(merged) < n_bins * 5:
        logger.warning("Insufficient data for RF binning: %d rows", len(merged))
        return pd.DataFrame()

    merged["delta_accuracy"] = merged["correct_oracle"] - merged["correct_base"]

    # Bin RF into quantiles
    bin_edges = np.linspace(0, 1, n_bins + 1)
    merged["rf_bin"] = pd.cut(
        merged["rf_weighted"],
        bins=bin_edges,
        labels=[f"[{bin_edges[i]:.1f}, {bin_edges[i+1]:.1f})" for i in range(n_bins)],
        include_lowest=True,
    )

    # Compute E[DeltaAccuracy] per bin with bootstrap CI
    rows = []
    for bin_label, bg in merged.groupby("rf_bin", observed=True):
        if len(bg) < 3:
            continue
        values = bg["delta_accuracy"].values.astype(float)
        mean, ci_lo, ci_hi = _bootstrap_ci(values, n_boot=n_boot)
        rf_midpoint = (bin_edges[rows.__len__()] + bin_edges[rows.__len__() + 1]) / 2 if len(rows) < n_bins else 0.5

        rows.append({
            "rf_bin": str(bin_label),
            "rf_midpoint": bg["rf_weighted"].mean(),
            "delta_accuracy_mean": mean,
            "delta_accuracy_ci_lo": ci_lo,
            "delta_accuracy_ci_hi": ci_hi,
            "n": len(bg),
        })

    return pd.DataFrame(rows)


def _bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and bootstrap percentile CI."""
    rng = np.random.RandomState(seed)
    mean = values.mean()
    boot_means = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    lo = np.percentile(boot_means, 100 * alpha)
    hi = np.percentile(boot_means, 100 * (1 - alpha))
    return mean, lo, hi


# ---------------------------------------------------------------------------
# Stage 7: Perturbation stability analysis
# ---------------------------------------------------------------------------

def _extract_perturbation_metadata(item_id: str) -> tuple[str, str]:
    """Extract base_id and perturbation type from perturbed item_id.

    E.g., 'finqa_dev_0_base_P1_field_reorder' -> ('finqa_dev_0_base', 'P1_field_reorder')
    """
    for tag in ["_P1_", "_P2_", "_P3_", "_P4_", "_P5_"]:
        if tag in item_id:
            idx = item_id.index(tag)
            return item_id[:idx], item_id[idx + 1:]
    return item_id, "original"


def stage7_perturbation_stability(
    df: pd.DataFrame,
    n_boot: int | None = None,
) -> dict[str, Any]:
    """Analyze answer stability across prompt perturbations.

    Args:
        df: DataFrame from perturbation experiment checkpoint.
            item_id contains perturbation metadata (e.g., 'finqa_dev_0_base_P1_field_reorder').

    Returns:
        Dict with stability metrics per regime.
    """
    if n_boot is None:
        n_boot = config.BOOTSTRAP_N

    # Extract perturbation metadata
    df = df.copy()
    parsed = df["item_id"].apply(_extract_perturbation_metadata)
    df["orig_id"] = parsed.apply(lambda x: x[0])
    df["perturb_type"] = parsed.apply(lambda x: x[1])

    results = {}

    # Per-regime accuracy summary
    accuracy_rows = []
    for (regime, perturb_type), group in df.groupby(["regime", "perturb_type"]):
        values = group["correct"].values.astype(float)
        if len(values) < 3:
            continue
        mean, ci_lo, ci_hi = _bootstrap_ci(values, n_boot=min(n_boot, 1000))
        accuracy_rows.append({
            "regime": regime,
            "perturbation": perturb_type,
            "accuracy": mean,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "n": len(values),
        })
    results["accuracy_by_perturbation"] = accuracy_rows

    # Within-item stability: for each (orig_id, regime), compute variance across perturbations
    stability_rows = []
    for (orig_id, regime), group in df.groupby(["orig_id", "regime"]):
        if len(group) < 2:
            continue
        acc_values = group["correct"].values.astype(float)
        stability_rows.append({
            "orig_id": orig_id,
            "regime": regime,
            "mean_accuracy": acc_values.mean(),
            "std_accuracy": acc_values.std(),
            "any_flip": int(acc_values.std() > 0),  # 1 if not all same answer
            "n_perturbations": len(acc_values),
        })

    stability_df = pd.DataFrame(stability_rows)
    if stability_df.empty:
        results["stability_summary"] = []
        return results

    # Aggregate stability per regime
    summary_rows = []
    for regime, rg in stability_df.groupby("regime"):
        summary_rows.append({
            "regime": regime,
            "mean_within_item_std": rg["std_accuracy"].mean(),
            "failure_rate": rg["any_flip"].mean(),
            "n_items": len(rg),
        })
    results["stability_summary"] = summary_rows

    # Levene's test: compare variance across regimes
    regime_groups = [
        rg["std_accuracy"].values
        for _, rg in stability_df.groupby("regime")
        if len(rg) >= 5
    ]
    if len(regime_groups) >= 2:
        try:
            stat, p_val = stats.levene(*regime_groups)
            results["levene_test"] = {"statistic": stat, "p_value": p_val}
        except Exception as e:
            results["levene_test"] = {"error": str(e)}

    return results


# ---------------------------------------------------------------------------
# Stage 8: Ablation degradation analysis
# ---------------------------------------------------------------------------

def _extract_ablation_metadata(item_id: str) -> tuple[str, str]:
    """Extract base_id and ablation level from ablated item_id.

    E.g., 'finqa_dev_0_base_A1' -> ('finqa_dev_0_base', 'A1')
    """
    for level in ["_A6", "_A5", "_A4", "_A3", "_A2", "_A1"]:
        if item_id.endswith(level):
            return item_id[: -len(level)], level[1:]
    return item_id, "baseline"


def stage8_ablation_analysis(
    ablation_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None = None,
    n_boot: int | None = None,
) -> dict[str, Any]:
    """Analyze performance degradation under alignment ablations.

    Args:
        ablation_df: DataFrame from ablation experiment.
        baseline_df: Optional DataFrame with unablated baseline results.
        n_boot: Bootstrap iterations.

    Returns:
        Dict with degradation metrics.
    """
    if n_boot is None:
        n_boot = config.BOOTSTRAP_N

    df = ablation_df.copy()
    parsed = df["item_id"].apply(_extract_ablation_metadata)
    df["orig_id"] = parsed.apply(lambda x: x[0])
    df["ablation"] = parsed.apply(lambda x: x[1])

    results = {}

    # Accuracy per (regime, ablation_level) with bootstrap CI
    accuracy_rows = []
    for (regime, ablation), group in df.groupby(["regime", "ablation"]):
        values = group["correct"].values.astype(float)
        if len(values) < 3:
            continue
        mean, ci_lo, ci_hi = _bootstrap_ci(values, n_boot=min(n_boot, 1000))
        accuracy_rows.append({
            "regime": regime,
            "ablation": ablation,
            "accuracy": mean,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "n": len(values),
        })
    results["accuracy_by_ablation"] = accuracy_rows

    # If we have baseline results, compute delta
    if baseline_df is not None and not baseline_df.empty:
        baseline_acc = {}
        for (regime, prompting), group in baseline_df.groupby(["regime", "prompting"]):
            baseline_acc[regime] = group["correct"].mean()

        for row in accuracy_rows:
            base = baseline_acc.get(row["regime"])
            if base is not None:
                row["delta_from_baseline"] = row["accuracy"] - base
                row["baseline_accuracy"] = base

    # Rank ablations by severity (most damaging first)
    if accuracy_rows:
        acc_df = pd.DataFrame(accuracy_rows)
        rank_rows = []
        for regime in acc_df["regime"].unique():
            regime_df = acc_df[acc_df["regime"] == regime].sort_values("accuracy")
            for rank, (_, row) in enumerate(regime_df.iterrows(), 1):
                rank_rows.append({
                    "regime": regime,
                    "ablation": row["ablation"],
                    "accuracy": row["accuracy"],
                    "severity_rank": rank,
                })
        results["severity_ranking"] = rank_rows

    return results


def plot_ablation_degradation(
    accuracy_data: list[dict],
    output_path: str | None = None,
    baseline_accuracies: dict[str, float] | None = None,
) -> None:
    """Line plot of accuracy vs ablation level, one line per regime."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    if not accuracy_data:
        return

    acc_df = pd.DataFrame(accuracy_data)

    fig, ax = plt.subplots(figsize=(10, 6))

    ablation_order = ["A1", "A2", "A3", "A4", "A5", "A6"]
    colors = {"R4": "#1f77b4", "R5": "#ff7f0e", "FC_NL": "#2ca02c"}

    for regime in sorted(acc_df["regime"].unique()):
        rdf = acc_df[acc_df["regime"] == regime]
        rdf = rdf.set_index("ablation").reindex(ablation_order).dropna(subset=["accuracy"])
        if rdf.empty:
            continue

        x = range(len(rdf))
        yerr_lo = rdf["accuracy"].values - rdf["ci_lo"].values
        yerr_hi = rdf["ci_hi"].values - rdf["accuracy"].values

        ax.errorbar(
            x, rdf["accuracy"], yerr=[yerr_lo, yerr_hi],
            fmt="o-", capsize=4, linewidth=2, markersize=7,
            label=regime, color=colors.get(regime, None),
        )

        # Baseline reference line
        if baseline_accuracies and regime in baseline_accuracies:
            ax.axhline(
                y=baseline_accuracies[regime], color=colors.get(regime, "gray"),
                linestyle="--", alpha=0.4,
            )

    ax.set_xticks(range(len(ablation_order)))
    ax.set_xticklabels([
        "A1\nShuffle", "A2\nObfuscate", "A3\nSeparate",
        "A4\nIndirect", "A5\nEmbed", "A6\nCombined",
    ], fontsize=9)
    ax.set_xlabel("Ablation Level", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Performance Degradation Under Alignment Ablations", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)
    plt.close()


def plot_perturbation_stability(
    stability_data: list[dict],
    output_path: str | None = None,
) -> None:
    """Bar chart of failure rate per regime with error bars."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    if not stability_data:
        return

    sdf = pd.DataFrame(stability_data)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: failure rate
    x = range(len(sdf))
    ax1.bar(x, sdf["failure_rate"], color="#E74C3C", edgecolor="black", alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sdf["regime"], fontsize=11)
    ax1.set_ylabel("Failure Rate\n(fraction with any answer flip)", fontsize=10)
    ax1.set_title("Answer Instability Under Perturbation", fontsize=12)
    ax1.set_ylim(0, 1.05)
    for i, row in sdf.iterrows():
        ax1.annotate(f"n={row['n_items']}", (i, row["failure_rate"]),
                     textcoords="offset points", xytext=(0, 8), fontsize=9, ha="center")

    # Right: mean within-item std
    ax2.bar(x, sdf["mean_within_item_std"], color="#3498DB", edgecolor="black", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sdf["regime"], fontsize=11)
    ax2.set_ylabel("Mean Within-Item Std Dev", fontsize=10)
    ax2.set_title("Answer Variance Across Perturbations", fontsize=12)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)
    plt.close()


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_delta_accuracy_by_rf(
    binned_df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """Plot E[DeltaAccuracy | RF bin] with error bars."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    fig, ax = plt.subplots(figsize=(8, 5))

    x = binned_df["rf_midpoint"]
    y = binned_df["delta_accuracy_mean"]
    yerr_lo = y - binned_df["delta_accuracy_ci_lo"]
    yerr_hi = binned_df["delta_accuracy_ci_hi"] - y

    ax.errorbar(x, y, yerr=[yerr_lo, yerr_hi], fmt="o-", capsize=5, linewidth=2, markersize=8)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Reconstruction Fidelity (RF)", fontsize=12)
    ax.set_ylabel("E[ΔAccuracy]", fontsize=12)
    ax.set_title("Performance Gain from Oracle State vs. Reconstruction Quality", fontsize=13)
    ax.set_xlim(-0.05, 1.05)

    # Annotate sample sizes
    for _, row in binned_df.iterrows():
        ax.annotate(
            f"n={int(row['n'])}",
            (row["rf_midpoint"], row["delta_accuracy_mean"]),
            textcoords="offset points", xytext=(0, 12),
            fontsize=8, ha="center",
        )

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Saved plot to %s", output_path)
    plt.close()


def plot_accuracy_by_regime(
    accuracy_df: pd.DataFrame,
    output_path: str | None = None,
) -> None:
    """Bar chart of accuracy per regime with CIs."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    domains = accuracy_df["domain"].unique()

    for ax, domain in zip(axes, domains):
        dom_df = accuracy_df[accuracy_df["domain"] == domain]
        for prompting in dom_df["prompting"].unique():
            p_df = dom_df[dom_df["prompting"] == prompting].sort_values("regime")
            yerr_lo = p_df["accuracy"] - p_df["ci_lo"]
            yerr_hi = p_df["ci_hi"] - p_df["accuracy"]
            ax.errorbar(
                p_df["regime"], p_df["accuracy"],
                yerr=[yerr_lo, yerr_hi],
                fmt="o-", capsize=4, label=prompting, linewidth=1.5,
            )
        ax.set_title(domain, fontsize=13)
        ax.set_ylabel("Accuracy", fontsize=11)
        ax.set_xlabel("Regime", fontsize=11)
        ax.legend()
        ax.set_ylim(0, 1.05)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Full analysis pipeline
# ---------------------------------------------------------------------------

def run_full_analysis(
    results: list[dict],
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Run all 6 analysis stages and generate plots."""
    if output_dir is None:
        output_dir = config.OUTPUT_DIR

    df = results_to_dataframe(results)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    analysis = {}

    # Stage 1
    logger.info("Stage 1: RF Measurement")
    rf_summary = stage1_rf_measurement(df)
    rf_summary.to_csv(out / "stage1_rf_summary.csv", index=False)
    analysis["rf_summary"] = rf_summary.to_dict("records")

    # Stage 2
    logger.info("Stage 2: Accuracy per regime")
    acc_df = stage2_accuracy(df)
    acc_df.to_csv(out / "stage2_accuracy.csv", index=False)
    analysis["accuracy"] = acc_df.to_dict("records")
    plot_accuracy_by_regime(acc_df, str(out / "accuracy_by_regime.png"))

    # Stage 3
    logger.info("Stage 3: RF vs accuracy correlation")
    corr = stage3_correlation(df)
    analysis["correlation"] = corr

    # Stage 3b: RF bucket analysis
    logger.info("Stage 3b: RF vs accuracy by bucket")
    bucket_df = rf_accuracy_by_bucket(df)
    if not bucket_df.empty:
        bucket_df.to_csv(out / "rf_accuracy_buckets.csv", index=False)
        plot_rf_vs_accuracy_buckets(bucket_df, str(out / "rf_vs_accuracy_buckets.png"))
        analysis["rf_accuracy_buckets"] = bucket_df.to_dict("records")

    calibration = rf_accuracy_calibration(df)
    analysis["rf_accuracy_calibration"] = calibration

    plot_rf_accuracy_scatter(df, str(out / "rf_accuracy_scatter.png"))

    # Stage 4
    logger.info("Stage 4: Controlled intervention analysis")
    for prompting in ["vanilla", "cot"]:
        interv = stage4_intervention(df, prompting=prompting)
        interv.to_csv(out / f"stage4_intervention_{prompting}.csv", index=False)
        analysis[f"intervention_{prompting}"] = interv.to_dict("records")

    # Stage 5
    logger.info("Stage 5: Mediation analysis")
    for domain in df["domain"].unique():
        dom_df = df[df["domain"] == domain]
        med = stage5_mediation(dom_df)
        analysis[f"mediation_{domain}"] = med

    # Stage 6
    logger.info("Stage 6: Distractor sensitivity")
    dist = stage6_distractor_sensitivity(df)
    dist.to_csv(out / "stage6_distractor_sensitivity.csv", index=False)
    analysis["distractor_sensitivity"] = dist.to_dict("records")

    # Key plot
    logger.info("Computing E[DeltaAccuracy | RF bin]")
    binned = compute_delta_accuracy_by_rf_bin(df)
    if not binned.empty:
        binned.to_csv(out / "delta_accuracy_by_rf_bin.csv", index=False)
        plot_delta_accuracy_by_rf(binned, str(out / "delta_accuracy_by_rf.png"))
        analysis["delta_accuracy_by_rf"] = binned.to_dict("records")

    # Save full analysis
    import json
    with open(out / "analysis_results.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)

    logger.info("Analysis complete. Results saved to %s", out)
    return analysis
