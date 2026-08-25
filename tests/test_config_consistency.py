"""Every scientific module default must equal the frozen configuration.

The modules carry defaults so they can be used standalone, which means each
pre-specified quantity exists in two places. Nothing in the type system ties them
together: a value revised in ``study_config.yaml`` leaves the module default stale,
and it then applies silently at any call site that omits the argument. These tests
are the tie.
"""

from __future__ import annotations

import pytest

import pxr.data.splits as splits
import pxr.stats.fairness as fairness
import pxr.stats.power as power
from pxr.config import EXPECTED_VIEW_LEVELS, load_config

REAL = "config/study_config.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_config(REAL)


def _cases(cfg):
    analysis, positivity = cfg.analysis, cfg.analysis["positivity"]
    return [
        ("fairness.DEFAULT_ADJUSTMENT_STRATA",
         tuple(fairness.DEFAULT_ADJUSTMENT_STRATA), tuple(analysis["adjust_for"])),
        ("fairness.EQUIVALENCE_MARGIN",
         fairness.EQUIVALENCE_MARGIN, analysis["outcomes"]["independence_margin"]),
        ("fairness.MIN_POSITIVES_PER_CELL",
         fairness.MIN_POSITIVES_PER_CELL, positivity["min_positives_per_cell"]),
        ("fairness.MAX_REWEIGHT_DISTANCE",
         fairness.MAX_REWEIGHT_DISTANCE, positivity["max_reweight_distance"]),
        ("fairness.MAX_REWEIGHT_RATIO",
         fairness.MAX_REWEIGHT_RATIO, positivity["max_reweight_ratio"]),
        ("fairness.MAX_DROPPED_SHARE",
         fairness.MAX_DROPPED_SHARE, positivity["max_dropped_share"]),
        ("fairness.DEFAULT_AGE_BANDS",
         tuple(fairness.DEFAULT_AGE_BANDS), tuple(positivity["age_bands"])),
        ("fairness.DEFAULT_AGE_BAND_LABELS",
         tuple(fairness.DEFAULT_AGE_BAND_LABELS), tuple(cfg.age_band_labels)),
        ("power.DEFAULT_AGE_BANDS",
         tuple(power.DEFAULT_AGE_BANDS), tuple(positivity["age_bands"])),
        ("power.DEFAULT_AGE_THRESHOLD",
         power.DEFAULT_AGE_THRESHOLD, cfg.demographics["primary_age_threshold"]),
        ("splits.DEFAULT_N_FOLDS", splits.DEFAULT_N_FOLDS, cfg.splits["n_folds"]),
        ("splits.DEFAULT_VAL_FRACTION",
         splits.DEFAULT_VAL_FRACTION, cfg.splits["val_fraction"]),
        ("splits.DEFAULT_MIN_VAL_STRATUM",
         splits.DEFAULT_MIN_VAL_STRATUM, cfg.splits["min_val_stratum"]),
    ]


class TestModuleDefaultsMatchConfig:
    def test_every_default_equals_its_configured_value(self, cfg):
        stale = [
            f"{name}: module has {module!r}, config has {configured!r}"
            for name, module, configured in _cases(cfg)
        ]
        stale = [
            line for line, (_, module, configured) in zip(stale, _cases(cfg), strict=True)
            if module != configured
        ]
        assert not stale, "module defaults have drifted from the config:\n" + "\n".join(stale)

    def test_the_check_covers_every_scientific_constant(self, cfg):
        """A new module constant must be added here, not silently left untied."""
        covered = {name.split(".", 1)[1] for name, _, _ in _cases(cfg)}
        declared = {n for n in fairness.__all__ if n.isupper()}
        untied = declared - covered - _SUPERSEDED_CONSTANTS
        assert not untied, (
            f"fairness exports scientific constants with no config tie: "
            f"{sorted(untied)}. Add them to _cases, or to _SUPERSEDED_CONSTANTS if "
            "they belong to the retired demographic-primary design."
        )


#: Constants belonging to the superseded demographic-primary design. They have no
#: configured counterpart on purpose - ``standardization.reference_mix`` is absent
#: from the study config because the current estimand standardises to the site's own
#: disease-positive age-band x sex distribution, not to a fixed acquisition mixture.
_SUPERSEDED_CONSTANTS = {"DEFAULT_REFERENCE_MIX"}


class TestSupersededConstantsStayOffThePrimaryPath:
    """The retired 50/50 acquisition mixture must not reach the primary estimand."""

    def test_the_primary_estimator_does_not_use_the_retired_mixture(self):
        import inspect

        for fn in (fairness.analyse_acquisition, fairness.demographic_support,
                   fairness.acquisition_gap, fairness.two_proportion_test):
            source = inspect.getsource(fn)
            assert "DEFAULT_REFERENCE_MIX" not in source, (
                f"{fn.__name__} reaches the superseded acquisition mixture; the "
                "primary analysis standardises over demographic strata, not views"
            )

    def test_the_retired_mixture_is_confined_to_superseded_helpers(self):

        users = {
            name for name, obj in vars(fairness).items()
            if callable(obj) and getattr(obj, "__module__", "") == fairness.__name__
            and "DEFAULT_REFERENCE_MIX" in _safe_source(obj)
        }
        assert users <= {"standardise_rate", "_legacy_delta_gap", "positivity_report"}, (
            f"unexpected users of the superseded mixture: {sorted(users)}"
        )


def _safe_source(obj) -> str:
    import inspect

    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):  # pragma: no cover - builtins and C callables
        return ""


class TestExposureConvention:
    def test_the_reference_level_comes_first(self, cfg):
        """PA is the reference, AP the exposed, so the gap stays FNR_AP - FNR_PA."""
        assert list(cfg.exposure_levels) == EXPECTED_VIEW_LEVELS == ["PA", "AP"]

    def test_the_estimator_defaults_agree_with_the_config(self, cfg):
        import inspect

        configured = tuple(cfg.exposure_levels)
        for fn in (fairness.analyse_acquisition, fairness.acquisition_gap,
                   fairness.two_proportion_test):
            default = inspect.signature(fn).parameters["levels"].default
            assert tuple(default) == configured, (
                f"{fn.__name__} defaults to {default}, config says {configured}; "
                "a mismatch silently flips the sign of every reported gap"
            )


class TestStrataAgreeAcrossTheAnalysis:
    def test_gate_standardisation_and_positivity_name_the_same_strata(self, cfg):
        analysis = cfg.analysis
        assert (tuple(analysis["adjust_for"])
                == tuple(analysis["standardization"]["strata"])
                == tuple(analysis["positivity"]["strata"]))

    def test_the_exposure_is_not_one_of_its_own_adjustment_variables(self, cfg):
        assert cfg.exposure not in cfg.analysis["adjust_for"]

    def test_no_finding_stays_out_of_the_primary_family(self, cfg):
        assert "No Finding" in cfg.secondary_lane

    def test_descriptive_sites_are_not_inferential(self, cfg):
        descriptive = set(cfg.analysis.get("descriptive_sites") or [])
        assert not (descriptive & set(cfg.inferential_sites))
