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
        # Allow the label vocabulary and official MIMIC filename, neither a dataset.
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
            # Exempt prereg.py, whose historical record is asserted separately.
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


class TestCheckpointsCannotHideChangedTrainingSettings:
    """A checkpoint must prove the settings it was trained under, not just its folds.

    ``CheckpointProvenance`` records no hyperparameter, so ``assert_matches`` cannot
    see a changed learning rate, image size, augmentation or seed. ``train_fold``
    writes them to a sidecar; ``training_settings_differ`` reads it back, and both
    ``load_checkpoint`` and the re-stamp tool use that one implementation.
    """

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
        from pxr.model.train import training_settings_differ
        tc = self._train_cfg(cfg)
        assert training_settings_differ(
            self._sidecar(tmp_path, tc), "mimic-cxr", 0, tc) == []

    def test_a_missing_sidecar_is_refused(self, cfg, tmp_path):
        """Absence of a record is not evidence of agreement."""
        from pxr.model.train import training_settings_differ
        problems = training_settings_differ(
            tmp_path, "mimic-cxr", 0, self._train_cfg(cfg))
        assert problems and "no training configuration recorded" in problems[0]

    @pytest.mark.parametrize("field,value", [
        ("lr", 0.001),                  # Change the optimisation.
        ("image_size", 320),            # Change the input geometry.
        ("horizontal_flip", True),      # Enable the augmentation the study prohibits.
        ("seed", 7),                    # Change initialisation and shuffling.
        ("positive_weighting", False),  # Change the loss.
        ("max_positive_weight", 5.0),
        ("rotation_degrees", 15.0),
        ("weight_decay", 0.1),
        ("batch_size", 8),
    ])
    def test_a_changed_training_setting_is_refused(self, cfg, tmp_path, field, value):
        from pxr.model.train import training_settings_differ
        tc = self._train_cfg(cfg)
        problems = training_settings_differ(
            self._sidecar(tmp_path, tc, **{field: value}), "mimic-cxr", 0, tc)
        assert any(field in p for p in problems), problems

    def test_every_train_config_field_is_classified(self, cfg):
        """A new TrainConfig field must be guarded or explicitly exempt."""
        from pxr.model.train import EXEMPT_FROM_PROVENANCE, MODEL_DETERMINING
        unclassified = (set(vars(self._train_cfg(cfg)))
                        - set(MODEL_DETERMINING) - set(EXEMPT_FROM_PROVENANCE))
        assert not unclassified, (
            f"TrainConfig fields neither guarded nor exempt: {sorted(unclassified)}")

    def test_load_checkpoint_applies_the_same_check(self):
        """One implementation of 'same experiment', not two that can drift."""
        import inspect

        from pxr.model.train import load_checkpoint
        source = inspect.getsource(load_checkpoint)
        assert "training_settings_differ" in source
        assert "train_config" in inspect.signature(load_checkpoint).parameters

    def test_the_restamp_tool_shares_that_implementation(self):
        text = (REPO / "scripts" / "restamp_checkpoints.py").read_text(encoding="utf-8")
        assert "training_settings_differ" in text
        assert "def training_settings_differ" not in text, "duplicate implementation"


class TestPipelineCallSitesVerifyTrainingSettings:
    """Every notebook that loads a checkpoint must pass the current TrainConfig."""

    def test_every_notebook_load_checkpoint_passes_train_config(self):
        offenders = []
        for path in sorted((REPO / "notebooks").glob("*.ipynb")):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            text = chr(10).join("".join(c["source"]) for c in cells
                              if c["cell_type"] == "code")
            for m in re.finditer(r"load_checkpoint\(", text):
                seg, depth, end = text[m.start():], 0, 0
                for i, ch in enumerate(seg):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            end = i
                            break
                if "train_config" not in seg[:end + 1]:
                    offenders.append(f"{path.name}: {' '.join(seg[:end+1].split())[:70]}")
        assert not offenders, f"load_checkpoint without train_config: {offenders}"


class TestTrainingHistoryCarriesItsProvenance:
    """A history file must be attributable to the checkpoint it describes.

    It changes no prediction, but an unstamped history from a previous run can be
    plotted or quoted as though it described the current model.
    """

    def _provenance(self, **over):
        from pxr.model.train import CheckpointProvenance
        base = dict(site="mimic-cxr", fold=0, split_fingerprint="abc123",
                    membership_fingerprint="def456",
                    labels=["Atelectasis"], architecture="densenet121",
                    cohort_hash="hash01")
        base.update(over)
        return CheckpointProvenance(**base)

    def _write(self, tmp_path, **over):
        import pandas as pd
        cols = dict(epoch=[0, 1], train_loss=[0.7, 0.5], val_loss=[0.7, 0.6],
                    val_macro_auroc=[0.5, 0.8], site="mimic-cxr", fold=0,
                    cohort_hash="hash01", split_fingerprint="abc123",
                    membership_fingerprint="def456")
        cols.update(over)
        pd.DataFrame(cols).to_csv(tmp_path / "mimic-cxr_fold0_history.csv", index=False)
        return tmp_path

    def test_a_matching_history_is_accepted(self, tmp_path):
        from pxr.model.train import history_provenance_differs
        assert history_provenance_differs(
            self._write(tmp_path), "mimic-cxr", 0, self._provenance()) == []

    def test_an_absent_history_is_reported(self, tmp_path):
        from pxr.model.train import history_provenance_differs
        problems = history_provenance_differs(tmp_path, "mimic-cxr", 0, self._provenance())
        assert problems and "no training history" in problems[0]

    def test_an_unstamped_history_is_refused(self, tmp_path):
        """Pre-stamping files carry no provenance; that is not agreement."""
        import pandas as pd
        pd.DataFrame({"epoch": [0], "val_macro_auroc": [0.8]}).to_csv(
            tmp_path / "mimic-cxr_fold0_history.csv", index=False)
        from pxr.model.train import history_provenance_differs
        problems = history_provenance_differs(tmp_path, "mimic-cxr", 0, self._provenance())
        assert problems and "predates history stamping" in problems[0]

    @pytest.mark.parametrize("column,value", [
        ("split_fingerprint", "WRONG"),
        ("membership_fingerprint", "WRONG"),
        ("cohort_hash", "WRONG"),
        ("fold", 3),
    ])
    def test_a_mismatched_history_is_refused(self, tmp_path, column, value):
        from pxr.model.train import history_provenance_differs
        problems = history_provenance_differs(
            self._write(tmp_path, **{column: value}), "mimic-cxr", 0, self._provenance())
        assert any(column in p for p in problems), problems

    def test_train_fold_stamps_what_the_validator_requires(self):
        import inspect

        from pxr.model.train import HISTORY_PROVENANCE, train_fold
        source = inspect.getsource(train_fold)
        for column in HISTORY_PROVENANCE:
            assert f"{column}=" in source, f"train_fold does not stamp {column}"

    def test_notebook_06_refuses_a_mismatched_history(self):
        cells = json.loads(
            (REPO / "notebooks" / "06_train.ipynb").read_text(encoding="utf-8"))["cells"]
        text = chr(10).join("".join(c["source"]) for c in cells)
        assert "history_provenance_differs" in text
        assert "refusing to plot a history" in text


class TestNotebooksCompile:
    """Every notebook cell must compile.

    ``ast.parse`` accepts a repeated keyword argument; only ``compile`` rejects it.
    A presence check on the argument name cannot tell one occurrence from two, which
    is how ``train_config=train_cfg, train_config=train_cfg`` reached three notebooks
    and left the pipeline unrunnable from notebook 06 onward.
    """

    @staticmethod
    def _without_magics(source: str) -> str:
        lines = []
        for line in source.split("\n"):
            stripped = line.lstrip()
            lines.append(" " * (len(line) - len(stripped)) + "pass"
                         if stripped.startswith(("!", "%")) else line)
        return "\n".join(lines)

    def test_every_code_cell_compiles(self):
        offenders = []
        for path in sorted((REPO / "notebooks").glob("*.ipynb")):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            code = [c for c in cells if c["cell_type"] == "code"]
            for index, cell in enumerate(code):
                try:
                    compile(self._without_magics("".join(cell["source"])),
                            f"{path.name}:{index}", "exec")
                except SyntaxError as exc:
                    offenders.append(f"{path.name} cell {index}: {exc.msg}")
        assert not offenders, f"notebook cells do not compile: {offenders}"

    def test_no_load_checkpoint_call_repeats_an_argument(self):
        offenders = []
        for path in sorted((REPO / "notebooks").glob("*.ipynb")):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            text = chr(10).join("".join(c["source"]) for c in cells
                                if c["cell_type"] == "code")
            for match in re.finditer(r"load_checkpoint\(", text):
                segment, depth, end = text[match.start():], 0, 0
                for i, ch in enumerate(segment):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            end = i
                            break
                call = segment[:end + 1]
                names = re.findall(r"[(,]\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", call)
                repeated = {n for n in names if names.count(n) > 1}
                if repeated:
                    offenders.append(f"{path.name}: {sorted(repeated)}")
        assert not offenders, f"repeated keyword arguments: {offenders}"
