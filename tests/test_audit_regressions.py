"""Regressions for the defects found in the pre-publication audit.

Each test pins one behaviour that was previously unguarded. They are grouped here
rather than scattered so the audit's findings stay traceable to the checks that
close them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pxr.config import load_config
from pxr.data.cohort import CohortBuildError, _derive_no_finding, apply_uncertain_policy
from pxr.data.splits import SplitError, assign_folds
from pxr.stats.fairness import (
    StandardisedGap,
    add_age_band,
    analyse_acquisition,
)

LABEL = "Cardiomegaly"


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/study_config.yaml")


class TestThinPopulationsCannotYieldACleanStandardisedResult:
    """F-03: replicates discarded wholesale must invalidate positivity."""

    # A replicate is discarded only when *no* stratum retains both arms, since
    # one-armed strata are dropped and the rest renormalised. So the fixture gives
    # exactly one two-armed stratum, held by two patients per arm: a resample loses
    # that stratum outright often enough to trip the gate, while the point estimate
    # still computes from the full sample.
    _PERMISSIVE = dict(min_positives=1, max_reweight_distance=1.0,
                       max_reweight_ratio=1e9)

    def _thin(self):
        ages = [30, 30, 30, 30] + [85] * 20 + [50] * 20
        views = ["AP", "AP", "PA", "PA"] + ["AP"] * 20 + ["PA"] * 20
        n = len(ages)
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({
            "patient_id": [f"p{i}" for i in range(n)],
            "view": views, "age": ages, "sex": ["Male"] * n,
            f"{LABEL}_true": np.ones(n),
            f"{LABEL}_predicted": (rng.random(n) > 0.3).astype(float),
        })
        return add_age_band(frame, on_unbanded="drop")

    def _run(self, frame, **over):
        kwargs = dict(site="thin", strata=("age_band", "sex"), replicates=400,
                      seed=1, max_dropped_share=0.05, **self._PERMISSIVE)
        kwargs.update(over)
        return analyse_acquisition(frame, LABEL, **kwargs)

    def test_a_high_discard_rate_clears_positivity_ok(self):
        standardised = self._run(self._thin()).standardised
        discarded = standardised.attempted_replicates - standardised.usable_replicates
        share = discarded / standardised.attempted_replicates
        assert share > 0.05, (
            f"fixture is not thin enough to exercise the gate (discarded {share:.1%})"
        )
        assert not standardised.positivity_ok, (
            "a standardised estimate resting on a minority of usable replicates was "
            "reported as positivity-clean"
        )

    def test_the_discard_rate_is_reported_not_just_flagged(self):
        notes = self._run(self._thin()).notes
        assert any("discarded" in note for note in notes), notes

    def test_the_gate_is_the_configured_tolerance_not_a_hidden_rule(self):
        """Raising the tolerance above the observed rate withdraws the objection.

        This fixture also fails demographic support outright, so ``positivity_ok``
        stays False either way; what must move with the tolerance is the discard
        finding itself.
        """
        strict = self._run(self._thin()).notes
        lenient = self._run(self._thin(), max_dropped_share=0.99).notes
        assert any("discarded replicates exceeded" in n for n in strict)
        assert not any("discarded replicates exceeded" in n for n in lenient)

    def test_a_healthy_population_keeps_positivity_ok(self):
        rng = np.random.default_rng(5)
        n = 4000
        frame = pd.DataFrame({
            "patient_id": [f"p{i}" for i in range(n)],
            "view": rng.choice(["AP", "PA"], n),
            "age": rng.integers(18, 100, n),
            "sex": rng.choice(["Male", "Female"], n),
            f"{LABEL}_true": np.ones(n),
            f"{LABEL}_predicted": (rng.random(n) > 0.3).astype(float),
        })
        frame = add_age_band(frame, on_unbanded="drop")
        result = analyse_acquisition(
            frame, LABEL, site="ok", strata=("age_band", "sex"),
            replicates=300, seed=1, max_dropped_share=0.05,
        )
        assert result.standardised.positivity_ok
        assert result.standardised.usable_replicates == 300


class TestNoFindingSemanticsArePinned:
    """F-05, retracted as a runtime guard and pinned as documented behaviour.

    The audit proposed refusing a row with no observed pathology. That is wrong for
    this study: these labels are mention-based, so "nothing mentioned" is the normal
    reading of a clear report and deriving ``No Finding = 1`` from it is the
    pre-specified rule. At this layer a lost join and a clear report are the same
    row. Join integrity is enforced upstream instead. What these tests pin is the
    derivation's actual contract, so a future change cannot alter it silently.
    """

    def _schema(self, cfg):
        return [cfg.harmonisation("mimic-cxr").get(x, x)
                for x in cfg.observation_schema("mimic-cxr")]

    def test_an_unmentioned_row_is_normal_by_design(self, cfg):
        row = dict.fromkeys(self._schema(cfg), np.nan)
        out = _derive_no_finding(pd.DataFrame([row]), cfg, "mimic-cxr")
        assert out["No Finding"].iloc[0] == 1.0

    def test_an_explicitly_negative_row_is_normal(self, cfg):
        row = dict.fromkeys(self._schema(cfg), 0.0)
        out = _derive_no_finding(pd.DataFrame([row]), cfg, "mimic-cxr")
        assert out["No Finding"].iloc[0] == 1.0

    def test_any_positive_pathology_blocks_no_finding(self, cfg):
        row = dict.fromkeys(self._schema(cfg), np.nan) | {"Edema": 1.0}
        out = _derive_no_finding(pd.DataFrame([row]), cfg, "mimic-cxr")
        assert out["No Finding"].iloc[0] == 0.0

    def test_an_unmodelled_pathology_still_blocks_no_finding(self, cfg):
        """Derivation spans the full observation schema, not the analysis subset."""
        row = dict.fromkeys(self._schema(cfg), np.nan) | {"Fracture": 1.0}
        out = _derive_no_finding(pd.DataFrame([row]), cfg, "mimic-cxr")
        assert out["No Finding"].iloc[0] == 0.0

    def test_equipment_alone_does_not_make_a_radiograph_abnormal(self, cfg):
        row = dict.fromkeys(self._schema(cfg), np.nan) | {"Support Devices": 1.0}
        out = _derive_no_finding(pd.DataFrame([row]), cfg, "mimic-cxr")
        assert out["No Finding"].iloc[0] == 1.0

    def test_an_uncertain_pathology_does_not_count_as_positive(self, cfg):
        row = dict.fromkeys(self._schema(cfg), np.nan) | {"Edema": -1.0}
        out = _derive_no_finding(pd.DataFrame([row]), cfg, "mimic-cxr")
        assert out["No Finding"].iloc[0] == 1.0


class TestUncertainPolicyCannotSilentlyNoOp:
    """F-06: a non-numeric label column must convert or refuse, never pass through."""

    def test_a_float_column_converts(self):
        out = apply_uncertain_policy(pd.DataFrame({"Edema": [-1.0, 1.0, 0.0]}),
                                     ["Edema"], "nan")
        assert np.isnan(out["Edema"].iloc[0])

    def test_an_integer_column_converts(self):
        out = apply_uncertain_policy(pd.DataFrame({"Edema": [-1, 1, 0]}),
                                     ["Edema"], "nan")
        assert np.isnan(out["Edema"].iloc[0])

    def test_a_numeric_string_column_converts_rather_than_passing_through(self):
        out = apply_uncertain_policy(pd.DataFrame({"Edema": ["-1", "1", "0"]}),
                                     ["Edema"], "nan")
        assert np.isnan(out["Edema"].iloc[0]), "uncertain label survived as -1"
        assert list(out["Edema"][1:]) == [1.0, 0.0]

    def test_a_non_numeric_column_is_refused(self):
        with pytest.raises(CohortBuildError, match="not numeric"):
            apply_uncertain_policy(pd.DataFrame({"Edema": ["yes", "no"]}),
                                   ["Edema"], "nan")

    def test_u_zeros_maps_uncertain_to_negative(self):
        out = apply_uncertain_policy(pd.DataFrame({"Edema": [-1.0, 1.0]}),
                                     ["Edema"], "u_zeros")
        assert out["Edema"].iloc[0] == 0.0


class TestFoldAssignmentRefusesAnAmbiguousIndex:
    """F-09: a non-unique index cannot silently misplace fold labels."""

    def test_a_duplicate_dataframe_index_raises_a_split_error(self):
        frame = pd.DataFrame({
            "patient_id": [f"p{i}" for i in range(20)],
            "view": ["AP", "PA"] * 10,
            "sex": ["Male", "Female"] * 10,
        }, index=[0] * 20)
        with pytest.raises(SplitError, match="index is not unique"):
            assign_folds(frame, is_training_site=True, stratify_by=["view", "sex"],
                         n_folds=5, seed=42)

    def test_a_reset_index_is_accepted(self):
        frame = pd.DataFrame({
            "patient_id": [f"p{i}" for i in range(20)],
            "view": ["AP", "PA"] * 10,
            "sex": ["Male", "Female"] * 10,
        }, index=[0] * 20).reset_index(drop=True)
        out = assign_folds(frame, is_training_site=True, stratify_by=["view", "sex"],
                           n_folds=5, seed=42)
        assert sorted(out["fold"].unique()) == [0, 1, 2, 3, 4]


def _standardised(raw, std, low, high, margin=0.02):
    """A StandardisedGap carrying a chosen magnitude-change interval."""
    return StandardisedGap(
        label=LABEL, site="mimic-cxr", stratum="view",
        gap_raw=raw, gap_standardised=std, delta=raw - std,
        delta_ci_low=(raw - std) - 0.004, delta_ci_high=(raw - std) + 0.004,
        magnitude_change=abs(std) - abs(raw),
        magnitude_ci_low=low, magnitude_ci_high=high,
        equivalence_margin=margin,
    )


class TestVerdictReadsMagnitudeNotSign:
    """F-18: attenuation and masking must not depend on the sign of the raw gap.

    The verdict previously keyed on ``delta = Gap_raw - Gap_standardised``. That
    agrees with the change in disparity magnitude only when the raw gap is positive,
    so a negative raw gap - which is what MIMIC shows - reported an attenuation as a
    masking and vice versa.
    """

    @pytest.mark.parametrize("raw, std", [(0.10, 0.04), (-0.10, -0.04)])
    def test_shrinking_the_disparity_is_attenuation_either_way(self, raw, std):
        gap = _standardised(raw, std, -0.070, -0.050)
        assert gap.magnitude_change == pytest.approx(-0.06)
        assert gap.verdict == "demographic_attenuation"

    @pytest.mark.parametrize("raw, std", [(0.04, 0.10), (-0.04, -0.10)])
    def test_growing_the_disparity_is_masking_either_way(self, raw, std):
        gap = _standardised(raw, std, 0.050, 0.070)
        assert gap.magnitude_change == pytest.approx(0.06)
        assert gap.verdict == "demographic_masking"

    def test_robust_needs_the_whole_interval_inside_the_margin(self):
        assert _standardised(0.10, 0.10, -0.010, 0.010).verdict == (
            "demographically_robust")

    def test_an_interval_covering_zero_but_wider_than_the_margin_is_inconclusive(self):
        assert _standardised(0.10, 0.10, -0.30, 0.30).verdict == "inconclusive"

    def test_a_missing_interval_is_not_estimated(self):
        assert _standardised(0.10, 0.04, float("nan"), float("nan")).verdict == (
            "not estimated")


class TestRelabellingTheExposureDoesNotChangeTheVerdict:
    """F-18: swapping AP and PA negates the gaps but not the magnitude change."""

    def _frame(self):
        rng = np.random.default_rng(5)
        rows = []
        for n, view, band, fnr in ((700, "PA", "40-59", 0.20), (200, "PA", "80+", 0.30),
                                   (200, "AP", "40-59", 0.30), (700, "AP", "80+", 0.40)):
            for _ in range(n):
                rows.append({"view": view, "age_band": band, "sex": "Female",
                             f"{LABEL}_true": 1,
                             f"{LABEL}_predicted": 0 if rng.random() < fnr else 1})
        return pd.DataFrame(rows)

    def test_gaps_negate_but_magnitude_and_verdict_are_preserved(self):
        frame = self._frame()
        flipped = frame.assign(view=frame["view"].map({"AP": "PA", "PA": "AP"}))
        kwargs = dict(levels=("PA", "AP"), replicates=1500, seed=42)
        a = analyse_acquisition(frame, LABEL, **kwargs).standardised
        b = analyse_acquisition(flipped, LABEL, **kwargs).standardised

        assert a.gap_raw == pytest.approx(-b.gap_raw)
        assert a.gap_standardised == pytest.approx(-b.gap_standardised)
        assert a.magnitude_change == pytest.approx(b.magnitude_change)
        assert a.verdict == b.verdict

    def test_the_old_sign_rule_would_have_flipped(self):
        """The bug this pins: delta changes sign under relabelling, magnitude does not."""
        frame = self._frame()
        flipped = frame.assign(view=frame["view"].map({"AP": "PA", "PA": "AP"}))
        kwargs = dict(levels=("PA", "AP"), replicates=1500, seed=42)
        a = analyse_acquisition(frame, LABEL, **kwargs).standardised
        b = analyse_acquisition(flipped, LABEL, **kwargs).standardised
        assert np.sign(a.delta) == -np.sign(b.delta)


class TestPrimaryIntervalSurvivesAFailedStandardisation:
    """F-19: the raw AP-PA interval must not be conditioned on the secondary stage.

    Every stratum here sits in exactly one arm, so standardisation is never
    identifiable; the raw contrast is unaffected and strongly significant.
    """

    def _frame(self):
        rng = np.random.default_rng(3)
        rows = []
        for n, view, band, sex, fnr in ((400, "PA", "60-79", "Female", 0.40),
                                        (400, "PA", "80+", "Male", 0.40),
                                        (400, "AP", "18-39", "Female", 0.10),
                                        (400, "AP", "40-59", "Male", 0.10)):
            for _ in range(n):
                rows.append({"view": view, "age_band": band, "sex": sex,
                             f"{LABEL}_true": 1,
                             f"{LABEL}_predicted": 0 if rng.random() < fnr else 1})
        return pd.DataFrame(rows)

    def test_raw_interval_is_estimated_and_excludes_zero(self):
        result = analyse_acquisition(self._frame(), LABEL, levels=("PA", "AP"),
                                     replicates=1000, seed=42)
        assert not np.isnan(result.raw.ci_low)
        assert not np.isnan(result.raw.ci_high)
        assert result.raw.significant

    def test_the_standardised_stage_still_reports_its_own_failure(self):
        result = analyse_acquisition(self._frame(), LABEL, levels=("PA", "AP"),
                                     replicates=1000, seed=42)
        assert not result.standardised.positivity_ok
        assert result.standardised.verdict == "not estimated"
