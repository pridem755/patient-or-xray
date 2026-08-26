"""Every scientific module default must equal the frozen configuration.

The modules carry defaults so they can be used standalone, which means each
pre-specified quantity exists in two places. Nothing in the type system ties them
together: a value revised in ``study_config.yaml`` leaves the module default stale,
and it then applies silently at any call site that omits the argument. These tests
are the tie.
"""

from __future__ import annotations

import pathlib

import pytest

import pxr.data.splits as splits
import pxr.stats.fairness as fairness
import pxr.stats.power as power
from pxr.config import EXPECTED_VIEW_LEVELS, load_config

REAL = "config/study_config.yaml"
REPO = pathlib.Path(__file__).resolve().parents[1]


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


#: Config values that are documentation, not instructions to the pipeline. Each must
#: say why, so "unused" is a deliberate classification rather than an oversight.
METADATA_ONLY: dict[str, str] = {
    "meta.study": "provenance label",
    "meta.config_version": "provenance label",
    "meta.title": "provenance label",
    "paths.figures": "output directory, used when figures are written",
    "paths.tables": "output directory, used when tables are written",
    "sites.mimic-cxr.display_name": "human-readable label for reports",
    "sites.mimic-cxr.keys.patient": "documents the source column the loader reads",
    "sites.mimic-cxr.keys.study": "documents the source column the loader reads",
    "sites.mimic-cxr.keys.image": "documents the source column the loader reads",
    "sites.mimic-cxr.keys.view": "documents the source column the loader reads",
    "sites.mimic-cxr.role": "documents the site's role in the design",
    "sites.mimic-cxr.uncertain_labels": "documents that the vocabulary carries -1",
    "labels.uncertain_policy.sensitivity": "the pre-registered sensitivity variant",
    "model.optimizer": "documents the optimiser train_fold uses",
    "model.deterministic": "documents the intent; seeding is explicit in train_fold",
    "model.channels": "documents the three-channel expansion the dataset performs",
    "model.pretrained": "documents ImageNet initialisation",
    "splits.note": "prose explaining why the official split is not used",
    "analysis.design.primary": "names the design in the preregistration",
    "analysis.primary_endpoint": "names the endpoint in the preregistration",
    "analysis.secondary_endpoints": "named in the preregistration",
    "analysis.supplementary_endpoints": "named in the preregistration",
    "analysis.standardization.reference": "names the target the code implements",
    "analysis.standardization.applies_to": "names the rates standardised",
    "analysis.calibration.sensitivity": "the pre-registered sensitivity variant",
    "analysis.calibration.fit_on": "documents that calibration uses validation only",
    "analysis.outcomes.magnitude_change": "documents the quantity the verdict reads",
    "analysis.outcomes.demographic_attenuation": "documents the verdict rule",
    "analysis.outcomes.demographic_masking": "documents the verdict rule",
    "analysis.interaction.min_events_per_cell": "supplementary lane threshold",
    "analysis.multiple_comparisons.primary_family_scope": "documents the family",
    "analysis.analysis_population.raw_gap": "documents the denominator",
    "analysis.analysis_population.standardised_gap": "documents the denominator",
}


#: Values the pipeline reads by indirection, so the literal key never appears in
#: source. Kept separate from METADATA_ONLY: these genuinely drive behaviour.
CONSUMED_INDIRECTLY: dict[str, str] = {
    "labels.observation_schema.chexpert14":
        "looked up by the value of sites.<site>.label_schema, so the schema name "
        "is never written literally in code",
    "labels.harmonisation.chexpert14":
        "looked up the same way by Config.harmonisation",
}


def _leaves(node, prefix=""):
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict) and value:
                yield from _leaves(value, path)
            else:
                # an empty mapping is itself a leaf value, not an absent key
                yield path
    return


class TestEveryConfigValueIsConsumedOrDeclaredMetadata:
    """A config that describes a procedure the code does not implement is a lie.

    The failure this prevents is specific: a value read as authoritative when
    writing the Methods section while the pipeline silently used something else.
    """

    def _codebase(self):
        import json
        parts = []
        for pattern in ("src/**/*.py", "scripts/*.py"):
            for path in REPO.glob(pattern):
                parts.append(path.read_text(encoding="utf-8"))
        for path in (REPO / "notebooks").glob("*.ipynb"):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            parts.append("\n".join("".join(c["source"]) for c in cells))
        return "\n".join(parts)

    def test_no_config_value_is_silently_inert(self, cfg):
        import re as _re
        blob = self._codebase()
        inert = []
        for path in _leaves(cfg.data):
            if path in METADATA_ONLY or path in CONSUMED_INDIRECTLY:
                continue
            key = path.split(".")[-1]
            if not _re.search(rf"""['"]{_re.escape(key)}['"]|\.{_re.escape(key)}\b""", blob):
                inert.append(path)
        assert not inert, (
            "config values neither consumed by the pipeline nor declared "
            f"metadata-only: {sorted(inert)}"
        )

    def test_metadata_declarations_still_exist(self, cfg):
        """A stale exemption is its own kind of drift."""
        present = set(_leaves(cfg.data))
        declared = {**METADATA_ONLY, **CONSUMED_INDIRECTLY}
        stale = [p for p in declared if p not in present]
        assert not stale, f"declarations name config keys that no longer exist: {stale}"


class TestExposureHasOneAuthoritativeSource:
    def test_allowed_views_drives_cohort_eligibility(self, cfg):
        from pxr.data.cohort import allowed_views
        assert allowed_views(cfg) == frozenset(cfg.cohort["allowed_views"])

    def test_eligibility_and_contrast_must_agree(self, cfg, tmp_path):
        """One exposure, defined once; the loader refuses a disagreement."""
        import yaml

        from pxr.config import ConfigError, load_config
        raw = yaml.safe_load((REPO / "config/study_config.yaml").read_text(encoding="utf-8"))
        raw["cohort"]["allowed_views"] = ["AP", "PA", "LATERAL"]
        path = tmp_path / "cfg.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        with pytest.raises(ConfigError, match="allowed_views"):
            load_config(path)

    def test_no_hardcoded_view_set_outranks_the_config(self):
        source = (REPO / "src/pxr/data/cohort.py").read_text(encoding="utf-8")
        assert "FRONTAL_CODES" not in source, (
            "a hardcoded frontal-view constant would silently outrank "
            "cohort.allowed_views"
        )
