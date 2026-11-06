"""Pin the statistical chain to values recorded before the 2026-11-05 reliability changes.

The cohort is synthetic, so these are not study results. A failure means a calculation
moved: treat it as a scientific change and document it, rather than updating the numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pxr.data.splits import assign_folds, fold_membership, membership_fingerprint, split_fingerprint
from pxr.stats.calibration import apply_calibration, calibrate_fold
from pxr.stats.fairness import (
    add_age_band,
    analyse_acquisition,
    benjamini_hochberg,
    holm_correct,
    two_proportion_test,
)

LABEL = "Edema"
GOLDEN = {
    "split_fingerprint": "9d3238e9e4f7a274",
    "membership_fingerprint": "bc0c31edfa85c692",
    "temperature": 0.42844428816965524,
    "threshold": 0.6279160162785923,
    "achieved_sensitivity": 0.9,
    "fnr_PA": 0.10633484162895927,
    "fnr_AP": 0.23529411764705882,
    "gap_raw": 0.12895927601809953,
    "gap_standardised": 0.12359936375888467,
    "magnitude_change": -0.005359912259214866,
    "raw_ci_low": 0.07642597028131078,
    "raw_ci_high": 0.17386167227131138,
    "std_ci_low": 0.0652968171281723,
    "std_ci_high": 0.17991274410065805,
    "magnitude_ci_low": -0.026407512438140678,
    "magnitude_ci_high": 0.013908347313243509,
    "p_value": 4.2202397268639884e-07,
    "holm": [0.03, 0.04, 0.04],
    "bh": [0.03, 0.03, 0.04],
}


def cohort() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    n = 3000
    age = rng.integers(18, 100, n).astype(float)
    view = np.where(rng.random(n) < 1 / (1 + np.exp(-.03 * (age - 60))), "AP", "PA")
    truth = (rng.random(n) < .35).astype(float)
    masked = rng.random(n) < .2
    return pd.DataFrame({
        "patient_id": [f"p{i:05d}" for i in range(n)],
        "site": "synthetic", "view": view, "age": age,
        "sex": np.where(rng.random(n) < .47, "Female", "Male"),
        f"{LABEL}_true": np.where(masked, np.nan, truth),
        f"{LABEL}_score": 1 / (1 + np.exp(-(2.5 * truth - .4 * (view == "AP") - 1
                                            + rng.normal(0, 1, n)))),
    })


@pytest.fixture(scope="module")
def run() -> dict:
    frame = assign_folds(cohort(), is_training_site=True, stratify_by=["view", "sex"], seed=42)
    role = fold_membership(0, frame, stratify_by=["view", "sex"], seed=42)
    fitted = calibrate_fold(frame[role == "val"], [LABEL], fold=0)
    decided = apply_calibration(frame, fitted, [LABEL])
    banded = add_age_band(decided)
    return {
        "frame": frame, "role": role, "fitted": fitted,
        "test": two_proportion_test(decided, LABEL),
        "result": analyse_acquisition(banded, LABEL, replicates=300, seed=42),
    }


class TestPartition:
    def test_fold_assignment(self, run):
        assert split_fingerprint(run["frame"]) == GOLDEN["split_fingerprint"]

    def test_validation_membership(self, run):
        assert membership_fingerprint(run["role"], run["frame"], fold=0) == (
            GOLDEN["membership_fingerprint"])


class TestCalibration:
    def test_temperature(self, run):
        assert run["fitted"].temperatures[LABEL]["global"] == pytest.approx(
            GOLDEN["temperature"], abs=1e-9)

    def test_threshold(self, run):
        assert run["fitted"].thresholds[LABEL] == pytest.approx(GOLDEN["threshold"], abs=1e-9)
        assert run["fitted"].achieved_sensitivity[LABEL] == pytest.approx(
            GOLDEN["achieved_sensitivity"], abs=1e-12)


class TestDisparity:
    @pytest.mark.parametrize("field", ["fnr_PA", "fnr_AP", "gap_raw", "p_value"])
    def test_raw_gap_and_test(self, run, field):
        test = run["test"]
        values = {"fnr_PA": test["rate_a"], "fnr_AP": test["rate_b"],
                  "gap_raw": test["difference"], "p_value": test["p_value"]}
        assert values[field] == pytest.approx(GOLDEN[field], abs=1e-12)

    def test_standardised_gap_and_bootstrap(self, run):
        estimate = run["result"].standardised
        observed = {
            "gap_standardised": estimate.gap_standardised,
            "magnitude_change": estimate.magnitude_change,
            "raw_ci_low": estimate.raw_ci[0], "raw_ci_high": estimate.raw_ci[1],
            "std_ci_low": estimate.standardised_ci[0],
            "std_ci_high": estimate.standardised_ci[1],
            "magnitude_ci_low": estimate.magnitude_ci_low,
            "magnitude_ci_high": estimate.magnitude_ci_high,
        }
        assert observed == pytest.approx({key: GOLDEN[key] for key in observed}, abs=1e-12)


class TestMultiplicity:
    def test_holm(self):
        adjusted = holm_correct([.01, .02, .04])["p_adjusted"].tolist()
        assert adjusted == pytest.approx(GOLDEN["holm"], abs=1e-12)

    def test_benjamini_hochberg(self):
        adjusted = benjamini_hochberg([.01, .02, .04])["p_adjusted"].tolist()
        assert adjusted == pytest.approx(GOLDEN["bh"], abs=1e-12)
