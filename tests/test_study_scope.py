"""The active study is MIMIC-CXR alone.

Section 19 of the scope reduction asks for regression tests proving that no
executable pathway expects a second dataset. These are cheap and they fail loudly
if a site, loader, or cross-site branch is reintroduced by accident.

References to CheXpert and NIH survive in two places by design, and both are
asserted here so that neither can be mistaken for a live dependency:

* ``chexpert14`` names the 14-class label vocabulary MIMIC-CXR ships, produced by
  the CheXbert labeller, and ``mimic-cxr-2.0.0-chexpert.csv`` is the official
  PhysioNet filename. Both name a labelling standard, not a dataset.
* The preregistration records why the second inferential site was withdrawn. That
  is history the study is required to keep, not a dependency.
"""

from __future__ import annotations

import json
import pathlib
import re

import pandas as pd
import pytest

from pxr.config import load_config
from pxr.data.cohort import _LOADERS, canonical_image_key

REAL = "config/study_config.yaml"
REPO = pathlib.Path(__file__).resolve().parents[1]
RETIRED = re.compile(r"(?i)\bchexpert\b|\bnih\b|chestx-ray14")


@pytest.fixture(scope="module")
def cfg():
    return load_config(REAL)


class TestConfigDeclaresOneSite:
    def test_exactly_one_site(self, cfg):
        assert cfg.site_names == ["mimic-cxr"]

    def test_training_and_inferential_are_that_site(self, cfg):
        assert cfg.training_sites == ["mimic-cxr"]
        assert cfg.inferential_sites == ["mimic-cxr"]

    def test_no_descriptive_or_transport_settings_remain(self, cfg):
        analysis = cfg.analysis
        assert "descriptive_sites" not in analysis
        assert "secondary" not in analysis["design"]
        assert "sensitivity_reference" not in analysis["standardization"]

    def test_the_design_is_single_institution(self, cfg):
        assert analysis_design(cfg) == "within_site_acquisition_disparity"

    def test_one_observation_schema(self, cfg):
        assert list(cfg.data["labels"]["observation_schema"]) == ["chexpert14"]


def analysis_design(cfg):
    return cfg.analysis["design"]["primary"]


class TestNoRetiredDatasetIsLoadable:
    def test_only_one_loader_is_registered(self):
        assert list(_LOADERS) == ["mimic-cxr"]

    def test_a_retired_site_cannot_be_built(self, cfg, tmp_path):
        from pxr.data.cohort import CohortBuildError, build_cohort

        for site in ("chexpert", "nih"):
            with pytest.raises((CohortBuildError, KeyError)):
                build_cohort(site, cfg, tmp_path, image_manifest=["x.jpg"])


class TestActiveSourceIsFreeOfRetiredDatasets:
    """Grep the executable surface, not just the imports."""

    ALLOWED = {
        # label-vocabulary name and the official MIMIC filename, not datasets
        "chexpert14", "mimic-cxr-2.0.0-chexpert.csv",
    }

    def _offending(self, text):
        out = []
        for i, line in enumerate(text.splitlines(), 1):
            if not RETIRED.search(line):
                continue
            stripped = line
            for allowed in self.ALLOWED:
                stripped = stripped.replace(allowed, "")
            if RETIRED.search(stripped):
                out.append((i, line.strip()))
        return out

    def test_source_modules_are_clean(self):
        offenders = {}
        for path in (REPO / "src").rglob("*.py"):
            # prereg.py carries the required historical record; asserted separately
            if path.name == "prereg.py":
                continue
            hits = self._offending(path.read_text(encoding="utf-8"))
            if hits:
                offenders[str(path.relative_to(REPO))] = hits
        assert not offenders, f"retired dataset references in source: {offenders}"

    def test_config_is_clean(self):
        text = (REPO / "config" / "study_config.yaml").read_text(encoding="utf-8")
        hits = [(n, ln) for n, ln in self._offending(text)
                if "labelling standard" not in ln and "PhysioNet" not in ln]
        assert not hits, f"retired dataset references in config: {hits}"

    def test_notebooks_are_clean(self):
        offenders = {}
        for path in sorted((REPO / "notebooks").glob("*.ipynb")):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            text = "\n".join("".join(c["source"]) for c in cells)
            hits = self._offending(text)
            if hits:
                offenders[path.name] = hits
        assert not offenders, f"retired dataset references in notebooks: {offenders}"


class TestPreregKeepsTheHistoryOnPurpose:
    def test_it_records_the_withdrawal(self):
        text = (REPO / "src" / "pxr" / "prereg.py").read_text(encoding="utf-8")
        assert "CheXpert arm was withdrawn" in text
        assert "0.51" in text and "0.52" in text

    def test_it_does_not_blame_the_dataset(self):
        text = (REPO / "src" / "pxr" / "prereg.py").read_text(encoding="utf-8")
        assert "no claim is made here that the CheXpert dataset is at fault" in text


class TestNoCrossSiteMachineryRemains:
    def test_tier_assignment_has_no_multi_site_rule(self):
        import inspect

        from pxr.stats.power import assign_tiers

        source = inspect.getsource(assign_tiers)
        assert "require_all_sites" not in source
        assert "sites_powered" not in source

    def test_fairness_exposes_no_replication_helper(self):
        import pxr.stats.fairness as fairness

        assert not [n for n in fairness.__all__ if "replicat" in n.lower()
                    and "replicates" not in n.lower()]
        assert not [n for n in fairness.__all__ if "transport" in n.lower()]


class TestGenericKeyNormalisationStillWorks:
    """``image_key_pattern`` is unused by MIMIC but recorded in the cache manifest.

    It is retained rather than removed: dropping it would change the persisted
    manifest schema and invalidate an image cache that is otherwise still valid.
    Since the branch survives, it stays covered.
    """

    def test_depth_keeps_the_trailing_components(self):
        keys = canonical_image_key(
            pd.Series(["files/p10/p10000032/s50414267/abc.jpg"]), depth=1)
        assert list(keys) == ["abc"]

    def test_a_pattern_joins_its_capture_groups(self):
        keys = canonical_image_key(
            pd.Series(["archive/subject7/study3/frontal.jpg"]),
            pattern=r"subject(\d+)/study(\d+)/(\w+)")
        assert list(keys) == ["7_3_frontal"]

    def test_a_pattern_without_groups_is_refused(self):
        from pxr.data.cohort import CohortBuildError

        with pytest.raises(CohortBuildError, match="capture groups"):
            canonical_image_key(pd.Series(["a.jpg"]), pattern="nogroups")


class TestRestampCannotBlessAnIncompatibleCheckpoint:
    """The re-stamp changes a config stamp, so it must prove nothing else moved.

    ``CheckpointProvenance`` records no training hyperparameter, so
    ``assert_matches`` cannot see a changed learning rate, image size, augmentation
    or seed. The sidecar written by ``train_fold`` does record them; the re-stamp is
    the only thing that reads it back.
    """

    def _tools(self):
        import sys
        sys.path.insert(0, str(REPO / "scripts"))
        from restamp_checkpoints import MODEL_DETERMINING, training_settings_differ
        return MODEL_DETERMINING, training_settings_differ

    def _train_cfg(self, cfg):
        from pxr.model.train import training_config_from
        return training_config_from(cfg)

    def _sidecar(self, tmp_path, train_cfg, fold=0, **overrides):
        recorded = {k: str(v) for k, v in vars(train_cfg).items()}
        recorded.update({k: str(v) for k, v in overrides.items()})
        (tmp_path / f"mimic-cxr_fold{fold}_config.json").write_text(
            json.dumps(recorded), encoding="utf-8")
        return tmp_path

    def test_an_identical_config_is_accepted(self, cfg, tmp_path):
        _, differ = self._tools()
        tc = self._train_cfg(cfg)
        assert differ(self._sidecar(tmp_path, tc), 0, tc) == []

    def test_a_missing_sidecar_is_refused(self, cfg, tmp_path):
        _, differ = self._tools()
        problems = differ(tmp_path, 0, self._train_cfg(cfg))
        assert problems and "no training config recorded" in problems[0]

    @pytest.mark.parametrize("field,value", [
        ("lr", 0.001),                 # different optimisation
        ("image_size", 320),           # different input geometry
        ("horizontal_flip", True),     # the prohibited augmentation
        ("seed", 7),                   # different initialisation and shuffling
        ("positive_weighting", False),  # different loss
        ("max_positive_weight", 5.0),
        ("rotation_degrees", 15.0),
    ])
    def test_a_changed_training_setting_is_refused(self, cfg, tmp_path, field, value):
        _, differ = self._tools()
        tc = self._train_cfg(cfg)
        problems = differ(self._sidecar(tmp_path, tc, **{field: value}), 0, tc)
        assert any(field in p for p in problems), problems

    def test_every_model_determining_field_is_guarded(self, cfg):
        """A new TrainConfig field must be classified, not silently unguarded."""
        guarded, _ = self._tools()
        tc = self._train_cfg(cfg)
        # labels and architecture are checked against the checkpoint's provenance;
        # num_workers changes throughput, not weights.
        exempt = {"labels", "architecture", "num_workers"}
        unguarded = set(vars(tc)) - set(guarded) - exempt
        assert not unguarded, (
            f"TrainConfig fields neither guarded nor exempt: {sorted(unguarded)}")
