from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pxr.stats.performance import (
    PerformanceError,
    view_contrasts,
    view_metrics,
    wilson_interval,
)

LABEL = "Edema"


def frame(n=3000, seed=0, *, shift_ap=0.0, prevalence=0.3):
    rng = np.random.default_rng(seed)
    view = np.where(rng.random(n) < 0.4, "AP", "PA")
    truth = (rng.random(n) < prevalence).astype(float)
    truth[rng.random(n) < 0.2] = np.nan
    signal = np.where(truth == 1, 1.0, 0.0) - np.where(view == "AP", shift_ap, 0.0) * (truth == 1)
    score = 1 / (1 + np.exp(-(signal * 1.5 + rng.normal(0, 1, n) - 0.5)))
    return pd.DataFrame({
        "patient_id": [f"p{i}" for i in range(n)], "view": view,
        f"{LABEL}_true": truth, f"{LABEL}_score": score,
        f"{LABEL}_predicted": np.where(np.isnan(truth), np.nan, (score > 0.45).astype(float)),
    })


class TestWilson:
    def test_matches_a_hand_calculation(self):
        low, high = wilson_interval(8, 10, 0.95)
        z = 1.959963984540054
        p, n = 0.8, 10
        centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        assert (low, high) == pytest.approx((centre - half, centre + half), abs=1e-12)

    def test_bounds_stay_inside_zero_and_one(self):
        assert wilson_interval(0, 20)[0] == 0.0
        assert wilson_interval(20, 20)[1] == 1.0

    def test_an_empty_denominator_is_undefined(self):
        assert all(np.isnan(wilson_interval(0, 0)))


class TestExtendedMetrics:
    def test_ppv_npv_and_rates_follow_the_confusion_counts(self):
        row = view_metrics(frame(), [LABEL], replicates=0).iloc[0]
        assert row.ppv == pytest.approx(row.tp / (row.tp + row.fp))
        assert row.npv == pytest.approx(row.tn / (row.tn + row.fn))
        assert row.n_positive == row.tp + row.fn
        assert row.fnr_ci_low <= row.fnr <= row.fnr_ci_high
        assert row.sensitivity_ci_low == pytest.approx(1 - row.fnr_ci_high, abs=1e-12)
        assert row.rate_ci_method == "wilson"
        assert row.score_source == "score" and row.aggregation == "pooled out-of-fold"

    def test_confusion_fnr_equals_the_primary_fnr(self):
        data = frame()
        metrics = view_metrics(data, [LABEL], replicates=0).set_index("view")
        positives = data[data[f"{LABEL}_true"] == 1]
        for view in ("AP", "PA"):
            primary = (positives[positives.view == view][f"{LABEL}_predicted"] == 0).mean()
            assert metrics.loc[view, "fnr"] == pytest.approx(primary, abs=1e-15)

    def test_auprc_interval_brackets_the_estimate(self):
        row = view_metrics(frame(), [LABEL], replicates=300).iloc[0]
        assert row.auprc_ci_low <= row.auprc <= row.auprc_ci_high

    def test_adding_auprc_leaves_the_auroc_interval_alone(self):
        from pxr.stats.performance import bootstrap_auroc

        data = frame()
        pa = data[(data.view == "PA")]
        expected = bootstrap_auroc(pa[f"{LABEL}_true"].to_numpy(), pa[f"{LABEL}_score"].to_numpy(),
                                   replicates=300, seed=42)
        row = view_metrics(data, [LABEL], replicates=300).set_index("view").loc["PA"]
        assert (row.auroc_ci_low, row.auroc_ci_high) == expected[:2]

    def test_undefined_metrics_are_named(self):
        data = frame()
        data.loc[(data.view == "AP") & (data[f"{LABEL}_true"] == 1), f"{LABEL}_true"] = 0.0
        row = view_metrics(data, [LABEL], replicates=0).set_index("view").loc["AP"]
        assert np.isnan(row.sensitivity) and np.isnan(row.fnr_ci_low)
        assert "no eligible positives" in row.undefined


class TestViewContrasts:
    def test_differences_are_ap_minus_pa(self):
        out = view_contrasts(frame(shift_ap=0.6), [LABEL], replicates=300).set_index("metric")
        metrics = view_metrics(frame(shift_ap=0.6), [LABEL], replicates=0).set_index("view")
        for metric in ("auroc", "auprc", "fpr"):
            assert out.loc[metric, "difference"] == pytest.approx(
                metrics.loc["AP", metric] - metrics.loc["PA", metric], abs=1e-12)
        assert out.loc["auroc", "ci_high"] < 0
        assert (out.status == "secondary").all()
        assert out.loc["auprc", "n_positive_AP"] == metrics.loc["AP", "n_positive"]

    def test_relabelling_flips_every_sign(self):
        data = frame(shift_ap=0.4)
        a = view_contrasts(data, [LABEL], replicates=200).set_index("metric")
        b = view_contrasts(data, [LABEL], levels=("AP", "PA"), replicates=200).set_index("metric")
        assert np.allclose(a.difference, -b.difference)

    def test_same_seed_gives_the_same_interval(self):
        data = frame()
        a = view_contrasts(data, [LABEL], replicates=200, seed=5)
        b = view_contrasts(data, [LABEL], replicates=200, seed=5)
        pd.testing.assert_frame_equal(a, b)

    def test_unknown_metric_is_refused(self):
        with pytest.raises(PerformanceError):
            view_contrasts(frame(), [LABEL], metrics=("brier",))

    def test_missing_decision_is_refused(self):
        data = frame()
        data.loc[data[f"{LABEL}_true"].notna().idxmax(), f"{LABEL}_predicted"] = np.nan
        with pytest.raises(PerformanceError, match="no decision"):
            view_contrasts(data, [LABEL], replicates=10)

    def test_auroc_interval_coverage(self):
        """Nominal 95% coverage, accepted within a Monte Carlo band.

        With 200 datasets the standard error of an empirical coverage of 0.95 is
        about 0.015; the band 0.90-0.99 is roughly three standard errors and also
        allows the small undercoverage typical of percentile intervals.
        """
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(11)
        big = frame(n=400_000, seed=99, shift_ap=0.5)
        big = big[big[f"{LABEL}_true"].notna()]
        truth = {v: roc_auc_score(big[big.view == v][f"{LABEL}_true"],
                                  big[big.view == v][f"{LABEL}_score"]) for v in ("AP", "PA")}
        target = truth["AP"] - truth["PA"]
        covered = 0
        for i in range(200):
            out = view_contrasts(frame(n=800, seed=int(rng.integers(1e9)), shift_ap=0.5),
                                 [LABEL], metrics=("auroc",), replicates=300, seed=i)
            covered += out.ci_low.iloc[0] <= target <= out.ci_high.iloc[0]
        assert 0.90 <= covered / 200 <= 0.99
