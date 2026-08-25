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
from pxr.stats.fairness import add_age_band, analyse_acquisition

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
