"""Regression tests for defects confirmed in the 2026-11-05 reliability review."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pxr.config import ConfigError, compute_scoped_hash, load_config
from pxr.data.cache import CacheError, CacheIndex, build_cache, read_images
from pxr.data.cohort import verify_manifest
from pxr.data.splits import SplitError, fold_membership, plan_validation_allocation
from pxr.provenance import ProvenanceError, compare_estimates, file_manifest
from pxr.stats.fairness import (
    FairnessError,
    analyse_acquisition,
    benjamini_hochberg,
    false_negative_rate,
    hierarchical_reading,
    holm_correct,
    two_proportion_test,
)

REPO = Path(__file__).resolve().parent.parent
REAL_CONFIG = REPO / "config" / "study_config.yaml"


class TestMultiplicityRefusesUntestedHypotheses:
    def test_holm_never_rejects_a_nan_p_value(self):
        with pytest.raises(FairnessError, match="not in \\[0, 1\\]"):
            holm_correct([0.001, float("nan")])

    def test_benjamini_hochberg_refuses_a_nan_p_value(self):
        with pytest.raises(FairnessError, match="not in \\[0, 1\\]"):
            benjamini_hochberg([0.001, float("nan")])

    @pytest.mark.parametrize("value", [-0.1, 1.5, float("inf")])
    def test_values_outside_the_unit_interval_are_refused(self, value):
        with pytest.raises(FairnessError):
            holm_correct([0.01, value])

    def test_boundary_values_are_valid(self):
        assert holm_correct([0.0, 1.0])["p_adjusted"].tolist() == [0.0, 1.0]

    def test_an_empty_family_stays_empty(self):
        assert holm_correct([]).empty


def reading_row(**values) -> pd.DataFrame:
    row = {"reject": True, "raw_ci_low": .05, "raw_ci_high": .2, "gap_raw": .1,
           "positivity_ok": True, "verdict": "demographically_robust"}
    return pd.DataFrame([{**row, **values}])


class TestHierarchyNeedsAnIntervalThatExcludesZero:
    @pytest.mark.parametrize("low,high", [(np.nan, np.nan), (np.nan, .2), (.05, np.nan)])
    def test_a_missing_interval_detects_nothing(self, low, high):
        result = hierarchical_reading(reading_row(raw_ci_low=low, raw_ci_high=high),
                                      meaningful=.06)
        assert not result["disparity_detected"].iloc[0]
        assert result["reading"].iloc[0] == "no disparity to interpret"

    @pytest.mark.parametrize("low,high,gap,expected", [
        (.05, .2, .1, True),
        (-.2, -.05, -.1, True),
        (-.01, .2, .1, False),
        (0.0, .2, .1, False),
        (-.2, 0.0, -.1, False),
    ])
    def test_a_finite_interval_reads_as_before(self, low, high, gap, expected):
        result = hierarchical_reading(
            reading_row(raw_ci_low=low, raw_ci_high=high, gap_raw=gap), meaningful=.06)
        assert bool(result["disparity_detected"].iloc[0]) is expected


def decisions(predicted: list[float]) -> pd.DataFrame:
    n = len(predicted)
    return pd.DataFrame({
        "E_true": [1.0] * n, "E_predicted": predicted,
        "view": (["PA", "AP"] * n)[:n],
        "age_band": ["18-39"] * n, "sex": ["Male"] * n,
    })


class TestAMissingDecisionIsNotADetection:
    def test_false_negative_rate(self):
        with pytest.raises(FairnessError, match="no E_predicted"):
            false_negative_rate(decisions([0.0, np.nan, 1.0, 1.0]), "E")

    def test_confirmatory_test(self):
        with pytest.raises(FairnessError, match="no E_predicted"):
            two_proportion_test(decisions([0.0, np.nan, 1.0, 1.0]), "E")

    def test_primary_analysis(self):
        with pytest.raises(FairnessError, match="no E_predicted"):
            analyse_acquisition(decisions([0.0, np.nan, 1.0, 1.0]), "E", replicates=10)

    def test_a_masked_negative_row_does_not_trip_the_guard(self):
        frame = decisions([0.0, 1.0]).assign(E_true=[1.0, np.nan], E_predicted=[0.0, np.nan])
        assert false_negative_rate(frame, "E") == 1.0


class TestCompareEstimatesComparesSomething:
    frame = pd.DataFrame({"k": [1], "x": [1.0]})

    def test_a_column_neither_table_holds_is_refused(self):
        with pytest.raises(ProvenanceError, match="typo"):
            compare_estimates(self.frame, self.frame, ["k"], ["typo"])

    def test_a_column_one_table_lacks_is_a_mismatch(self):
        other = self.frame.assign(y=2.0)
        assert not compare_estimates(self.frame, other, ["k"], ["y"])["match"].any()

    def test_missing_values_in_a_real_column_still_match(self):
        blank = self.frame.assign(x=np.nan)
        assert compare_estimates(blank, blank, ["k"], ["x"])["match"].all()


class TestManifestPaths:
    def test_paths_use_forward_slashes_on_every_platform(self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.csv").write_text("x", encoding="utf-8")
        assert file_manifest(tmp_path, ["*.csv"])["path"].tolist() == ["sub/a.csv"]


class TestValidationStrataMustExist:
    frame = pd.DataFrame({
        "patient_id": [str(i) for i in range(200)],
        "view": ["AP", "PA"] * 100,
        "fold": [i % 5 for i in range(200)],
    })

    def test_the_plan_refuses_an_absent_column(self):
        with pytest.raises(SplitError, match="absent column"):
            plan_validation_allocation(self.frame, stratify_by=["view", "sexx"],
                                       val_fraction=.15)

    def test_membership_refuses_an_absent_column(self):
        with pytest.raises(SplitError, match="absent column"):
            fold_membership(0, self.frame, stratify_by=["view"],
                            val_stratify_by=["view", "sexx"])

    def test_no_stratification_remains_a_deliberate_choice(self):
        plan = plan_validation_allocation(self.frame, stratify_by=[], val_fraction=.15)
        assert plan["n_val"].sum() == 30


def png(array: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


class TestCachePixels:
    def test_sixteen_bit_images_are_refused_rather_than_wrapped(self, tmp_path):
        pytest.importorskip("PIL")
        wide = (np.arange(256).reshape(16, 16) * 200).astype(np.uint16)
        with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
            archive.writestr("x.png", png(wide))
        with pytest.raises(CacheError, match="8-bit"):
            build_cache(tmp_path / "a.zip", ["x"], tmp_path / "cache", image_size=16)
        assert not (tmp_path / "cache").exists()

    def test_reads_follow_the_requested_order_across_shards(self, tmp_path):
        pytest.importorskip("PIL")
        ids = [f"{i:02d}" for i in range(7)]
        with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
            for i, name in enumerate(ids):
                archive.writestr(f"{name}.png", png(np.full((8, 8), i * 10, dtype=np.uint8)))
        index = build_cache(tmp_path / "a.zip", ids, tmp_path / "cache", image_size=8,
                            shard_size=3)
        order = ["06", "00", "03", "00"]
        assert read_images(index, order)[:, 0, 0].tolist() == [60, 0, 30, 0]

    def test_no_images_requested_returns_an_empty_batch(self):
        frame = pd.DataFrame({"image_id": ["a"], "shard": [0], "row": [0], "checksum": ["x"]})
        index = CacheIndex(frame=frame, directory=Path("."), manifest={"image_size": 4})
        assert read_images(index, []).shape == (0, 4, 4)

    def test_an_absent_image_is_named(self):
        frame = pd.DataFrame({"image_id": ["a"], "shard": [0], "row": [0], "checksum": ["x"]})
        index = CacheIndex(frame=frame, directory=Path("."), manifest={"image_size": 4})
        with pytest.raises(CacheError, match="ghost"):
            read_images(index, ["ghost"])


def edited_config(tmp_path: Path, change) -> Path:
    data = yaml.safe_load(REAL_CONFIG.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "study_config.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


class TestPathOverrides:
    def test_the_environment_relocates_artifacts(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PXR_DRIVE_ROOT", str(tmp_path))
        monkeypatch.setenv("PXR_LOCAL_SCRATCH", str(tmp_path / "scratch"))
        cfg = load_config(REAL_CONFIG)
        assert cfg.require_root() == tmp_path
        assert cfg.drive_path("cohorts") == tmp_path / "data" / "cohorts"
        assert cfg.paths["local_scratch"] == str(tmp_path / "scratch")

    def test_no_hash_moves_with_the_location(self, monkeypatch, tmp_path):
        monkeypatch.delenv("PXR_DRIVE_ROOT", raising=False)
        before = load_config(REAL_CONFIG)
        monkeypatch.setenv("PXR_DRIVE_ROOT", str(tmp_path))
        after = load_config(REAL_CONFIG)
        assert after.config_hash == before.config_hash
        for scope in ("cohort", "split", "model", "analysis"):
            assert (compute_scoped_hash(after.data, scope)
                    == compute_scoped_hash(before.data, scope))

    def test_an_empty_variable_changes_nothing(self, monkeypatch):
        monkeypatch.setenv("PXR_DRIVE_ROOT", "")
        assert load_config(REAL_CONFIG).paths["drive_root"].startswith("/content")

    def test_an_absent_root_says_how_to_fix_it(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PXR_DRIVE_ROOT", str(tmp_path / "unmounted"))
        with pytest.raises(ConfigError, match="PXR_DRIVE_ROOT"):
            load_config(REAL_CONFIG).require_root()


class TestManifestThresholdComesFromConfig:
    def write_metadata(self, directory: Path, cfg, n: int) -> None:
        files = cfg.sites["mimic-cxr"]["metadata_files"]
        ids = range(n)
        pd.DataFrame({"dicom_id": [f"d{i}" for i in ids], "subject_id": list(ids),
                      "study_id": list(ids), "ViewPosition": "AP"}).to_csv(
            directory / files["records"], index=False)
        labels = pd.DataFrame({"subject_id": list(ids), "study_id": list(ids)})
        for name in cfg.observation_schema("mimic-cxr"):
            labels[name] = 0.0
        labels.to_csv(directory / files["labels"], index=False)
        pd.DataFrame({"subject_id": list(ids), "gender": "F", "anchor_age": 50,
                      "anchor_year": 2150}).to_csv(directory / files["patients"], index=False)

    def outcome(self, tmp_path: Path, rate: float) -> bool:
        path = edited_config(
            tmp_path, lambda d: d["cohort"].update(min_manifest_match_rate=rate))
        cfg = load_config(path)
        self.write_metadata(tmp_path, cfg, 8)
        names = [f"d{i}" for i in range(8)] + ["unmatched1", "unmatched2"]
        report = verify_manifest("mimic-cxr", cfg, tmp_path, names).set_index("check")
        return bool(report.loc["held_matched", "ok"])

    def test_a_lower_configured_rate_is_honoured(self, tmp_path):
        assert self.outcome(tmp_path, 0.75)

    def test_a_higher_configured_rate_is_honoured(self, tmp_path):
        assert not self.outcome(tmp_path, 0.90)


class TestCheckpointsAreReadSafely:
    @pytest.fixture
    def torch(self):
        return pytest.importorskip("torch")

    def provenance(self, **changes):
        from pxr.model.train import CheckpointProvenance

        fields = dict(site="s", fold=0, split_fingerprint="a", membership_fingerprint="b",
                      labels=["x", "y"], architecture="densenet121", cohort_hash="c",
                      best_epoch=3, best_val_macro_auroc=.8, n_train=5, n_val=2)
        return CheckpointProvenance(**{**fields, **changes})

    def test_a_pickled_payload_does_not_execute(self, torch, tmp_path):
        from pxr.model.train import TrainError, read_checkpoint

        marker = tmp_path / "executed"

        class Payload:
            def __reduce__(self):
                return (Path.touch, (marker,))

        torch.save({"provenance": Payload()}, tmp_path / "evil.pt")
        with pytest.raises(TrainError, match="could not be read"):
            read_checkpoint(tmp_path / "evil.pt")
        assert not marker.exists()

    def test_a_truncated_file_is_reported_as_such(self, torch, tmp_path):
        from pxr.model.train import TrainError, read_checkpoint, save_checkpoint

        linear = torch.nn.Linear(2, 2)
        path = save_checkpoint(linear, self.provenance(), tmp_path)
        path.write_bytes(path.read_bytes()[:40])
        with pytest.raises(TrainError, match="could not be read"):
            read_checkpoint(path)

    def test_a_saved_checkpoint_round_trips(self, torch, tmp_path):
        from pxr.model.train import read_checkpoint, save_checkpoint

        linear = torch.nn.Linear(2, 2)
        payload = read_checkpoint(save_checkpoint(linear, self.provenance(), tmp_path))
        assert payload["provenance"]["fold"] == 0
        assert torch.equal(payload["state_dict"]["weight"], linear.state_dict()["weight"])

    def test_a_checkpoint_without_a_cohort_stamp_is_refused(self):
        from pxr.model.train import TrainError

        with pytest.raises(TrainError, match="trained on cohort None"):
            self.provenance(cohort_hash=None).assert_matches(
                split_fingerprint="a", membership_fingerprint="b", cohort_hash="current")


class TestInferenceInputs:
    frame = pd.DataFrame({"patient_id": ["a", "b"], "image_id": ["ia", "ib"]})

    def config(self):
        pytest.importorskip("torch")
        from pxr.model.train import TrainConfig

        return TrainConfig(labels=["x", "y"], num_workers=0)

    @pytest.mark.parametrize("blank", ["x", "y"])
    def test_rescoring_refuses_a_missing_saved_score(self, monkeypatch, blank):
        config = self.config()
        from pxr.model import train

        fresh = self.frame.assign(x=.5, y=.5)
        monkeypatch.setattr(train, "predict", lambda *a, **k: fresh)
        with pytest.raises(train.TrainError, match="no score"):
            train.rescore_difference(None, fresh.assign(**{blank: np.nan}), self.frame, None,
                                     config)

    def test_scoring_nobody_is_refused_clearly(self):
        config = self.config()
        from pxr.model.train import TrainError, predict

        with pytest.raises(TrainError, match="no patients to score"):
            predict(None, self.frame.iloc[0:0], None, config, device="cpu")

    def test_a_cache_of_the_wrong_size_is_refused(self):
        config = self.config()
        from pxr.model.train import CachedImageDataset, TrainError

        index = CacheIndex(frame=pd.DataFrame(), directory=Path("."),
                           manifest={"image_size": 64})
        with pytest.raises(TrainError, match="64px"):
            CachedImageDataset(self.frame, index, ["x"], train=False, config=config)


class TestRestampKeepsTheTrueOriginal:
    def load(self):
        pytest.importorskip("torch")
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "restamp", REPO / "scripts" / "restamp_checkpoints.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_a_second_restamp_cannot_replace_the_backup(self, tmp_path):
        restamp = self.load()
        path, backup = tmp_path / "a.pt", tmp_path / "a.pt.pre-restamp"
        path.write_text("original", encoding="utf-8")
        restamp.keep_original(path, backup)
        path.write_text("restamped", encoding="utf-8")
        restamp.keep_original(path, backup)
        assert backup.read_text(encoding="utf-8") == "original"


class TestRunEnvironment:
    def test_records_python_packages_and_settings(self):
        from pxr.provenance import run_environment

        frame = run_environment(bootstrap_seed=42).set_index("item")["value"]
        assert frame["bootstrap_seed"] == "42"
        assert frame["python"].count(".") == 2
        assert frame["numpy"] == np.__version__

    def test_an_absent_package_is_stated(self):
        from pxr.provenance import run_environment

        frame = run_environment(packages=("no-such-package",)).set_index("item")["value"]
        assert frame["no-such-package"] == "not installed"


def test_the_manuscript_family_uses_analysis_labels():
    cfg = load_config(REAL_CONFIG)
    family = cfg.posthoc["manuscript_primary_labels"]
    assert len(family) == 5
    assert set(family) <= set(cfg.analysis_labels)
