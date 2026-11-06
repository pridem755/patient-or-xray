"""Run the real cells of notebooks 02 to 06 on a small synthetic MIMIC-shaped tree.

Nothing here is study data. Notebooks 02 to 05 run unstubbed; notebook 06 runs up to the
point where it would train, which is what its guard exists to stop.
"""
from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pxr.config import load_config
from pxr.data.cache import CacheError

pytest.importorskip("torch", reason="notebook 06 imports the training module")
pytest.importorskip("PIL", reason="notebook 05 decodes images")

REPO = Path(__file__).resolve().parent.parent
N = 1500
SIZE = 16
NB02, NB03, NB04 = "02_build_cohorts", "03_power_gate", "04_freeze_prereg"
NB05, NB06 = "05_cache_images", "06_train"


def write_config(root: Path) -> None:
    data = yaml.safe_load((REPO / "config" / "study_config.yaml").read_text(encoding="utf-8"))
    data["paths"]["drive_root"] = (root / "drive").as_posix()
    data["paths"]["local_scratch"] = (root / "scratch").as_posix()
    data["model"]["image_size"] = SIZE
    power = data["analysis"]["power"]
    power.update(simulation_replicates=100, sensitivity_replicates=100, meaningful_effect=.30)
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "prereg").mkdir(exist_ok=True)
    (root / "config" / "study_config.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def write_sources(root: Path) -> None:
    from PIL import Image

    cfg = load_config(root / "config" / "study_config.yaml")
    site = cfg.site_names[0]
    files = cfg.sites[site]["metadata_files"]
    rng = np.random.default_rng(7)
    subjects = np.arange(10_000_000, 10_000_000 + N)
    studies = subjects + 40_000_000
    images = [f"dicom{i:05d}" for i in range(N)]

    metadata = cfg.drive_path("metadata") / site
    metadata.mkdir(parents=True)
    pd.DataFrame({
        "dicom_id": images, "subject_id": subjects, "study_id": studies,
        "ViewPosition": rng.choice(["AP", "PA"], N), "StudyDate": 21500615,
    }).to_csv(metadata / files["records"], index=False)

    labels = pd.DataFrame({"subject_id": subjects, "study_id": studies})
    for name in cfg.observation_schema(site):
        labels[name] = rng.choice([1.0, 0.0, -1.0, np.nan], N, p=[.45, .3, .05, .2])
    labels.to_csv(metadata / files["labels"], index=False)

    pd.DataFrame({
        "subject_id": subjects, "gender": rng.choice(["M", "F"], N),
        "anchor_age": rng.integers(18, 90, N), "anchor_year": 2150,
    }).to_csv(metadata / files["patients"], index=False)

    manifests = cfg.drive_path("manifests")
    manifests.mkdir(parents=True)
    names = [f"files/p10/{name}.png" for name in images]
    (manifests / f"{site}_manifest.txt").write_text("\n".join(names), encoding="utf-8")

    archives = cfg.drive_path("raw_zips")
    archives.mkdir(parents=True)
    buffer = io.BytesIO()
    Image.fromarray(np.full((SIZE, SIZE), 128, dtype=np.uint8)).save(buffer, "PNG")
    with zipfile.ZipFile(archives / cfg.sites[site]["image_archive"], "w") as archive:
        for name in names:
            archive.writestr(name, buffer.getvalue())


def execute(name: str, root: Path, *, replace: dict[str, str] | None = None) -> dict:
    """Run a notebook from its first ``load_config`` cell and return its namespace."""
    cells = json.loads((REPO / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in cells["cells"] if c["cell_type"] == "code"]
    start = next(i for i, text in enumerate(code) if "load_config(" in text)
    namespace = {"REPO": root.as_posix(), "__name__": "__main__"}
    for text in code[start:]:
        for old, new in (replace or {}).items():
            text = text.replace(old, new)
        exec(compile(text, name, "exec"), namespace)
    return namespace


def config(root: Path):
    return load_config(root / "config" / "study_config.yaml")


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    root = tmp_path_factory.mktemp("pipeline")
    write_config(root)
    (root / "drive").mkdir()
    write_sources(root)
    for name in (NB02, NB03, NB04, NB05):
        execute(name, root)
    return root


class TestAFreshRunBuildsEachStage:
    def test_notebook_02_writes_the_cohort(self, tree):
        cfg = config(tree)
        cohort = pd.read_parquet(
            cfg.drive_path("cohorts") / cfg.artifact_name("cohort", site=cfg.site_names[0]))
        assert len(cohort) == N
        assert set(cohort["config_hash"]) == {cfg.cohort_hash}

    def test_notebook_03_writes_the_tiers(self, tree):
        cfg = config(tree)
        tiers = pd.read_csv(cfg.drive_path("analysis") / f"label_tiers_{cfg.analysis_hash}.csv")
        assert set(tiers["label"]) == set(cfg.analysis_labels)
        assert (tiers["tier"] == "primary").any()

    def test_notebook_04_records_every_patient_and_fold(self, tree):
        cfg = config(tree)
        folds = pd.read_parquet(cfg.drive_path("splits") / f"folds_{cfg.split_hash}.parquet")
        marks = pd.read_csv(cfg.drive_path("splits") / f"fingerprints_{cfg.split_hash}.csv")
        assert folds["patient_id"].nunique() == N
        assert sorted(marks["fold"]) == list(range(cfg.n_folds))

    def test_notebook_05_builds_a_cache_that_covers_the_cohort(self, tree):
        from pxr.data.cache import load_cache

        cfg = config(tree)
        site = cfg.site_names[0]
        cohort = pd.read_parquet(
            cfg.drive_path("cohorts") / cfg.artifact_name("cohort", site=site))
        index = load_cache(cfg.drive_path("image_cache") / site,
                           cohort_ids=cohort["image_id"], config_hash=cfg.cohort_hash)
        assert len(index) == N


class TestTheFreezeOutlivesTheRuntime:
    def test_the_config_and_plan_reach_the_artifact_root(self, tree):
        analysis = config(tree).drive_path("analysis")
        assert len(list(analysis.glob("study_config_*.yaml"))) == 1
        plans = list(analysis.glob("analysis_plan_*.md"))
        assert len(plans) == 1
        assert "Preregistered Analysis Plan" in plans[0].read_text(encoding="utf-8")

    def test_a_second_freeze_keeps_the_first(self, tmp_path, tree):
        root = tmp_path / "again"
        shutil.copytree(tree, root)
        write_config(root)
        analysis = config(root).drive_path("analysis")
        first = {path.name for path in analysis.glob("analysis_plan_*.md")}
        execute(NB04, root, replace={"frozen = freeze_config(cfg, ": (
            "import time; time.sleep(1.1)\nfrozen = freeze_config(cfg, ")})
        kept = {path.name for path in analysis.glob("analysis_plan_*.md")}
        assert first < kept


class TestTrainingNeedsConsent:
    def run(self, root: Path, monkeypatch, *, allow: bool) -> list:
        calls = []

        class Reached(Exception):
            pass

        def fake_train(*args, **kwargs):
            calls.append(kwargs["fold"])
            raise Reached

        monkeypatch.setattr("pxr.model.train.train_fold", fake_train)
        replace = {"ALLOW_TRAINING = False": "ALLOW_TRAINING = True"} if allow else None
        with pytest.raises(Reached if allow else RuntimeError,
                           match=None if allow else "ALLOW_TRAINING"):
            execute(NB06, root, replace=replace)
        return calls

    def test_absent_checkpoints_stop_the_notebook(self, tree, monkeypatch):
        assert self.run(tree, monkeypatch, allow=False) == []

    def test_the_flag_reaches_training(self, tree, monkeypatch):
        assert self.run(tree, monkeypatch, allow=True) == [0]


def test_notebooks_refuse_an_unmounted_root(tmp_path):
    from pxr.config import ConfigError

    write_config(tmp_path)
    with pytest.raises(ConfigError, match="does not exist"):
        execute(NB02, tmp_path)


def test_a_missing_manifest_says_where_to_look(tmp_path):
    write_config(tmp_path)
    (tmp_path / "drive").mkdir()
    with pytest.raises(FileNotFoundError, match="Data access"):
        execute(NB02, tmp_path)


def cache_files(root: Path) -> dict[str, bytes]:
    folder = config(root).drive_path("image_cache")
    return {f.relative_to(folder).as_posix(): f.read_bytes()
            for f in folder.rglob("*") if f.is_file()}


class TestExistingShardsWithoutTheArchive:
    @pytest.fixture
    def copy(self, tmp_path, tree):
        root = tmp_path / "copy"
        shutil.copytree(tree, root)
        write_config(root)
        return root

    @staticmethod
    def without_archive(root):
        shutil.rmtree(config(root).drive_path("raw_zips"))
        return root

    @staticmethod
    def cache_dir(root):
        cfg = config(root)
        return cfg.drive_path("image_cache") / cfg.site_names[0]

    def edit_manifest(self, root, **changes):
        path = self.cache_dir(root) / "manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

    def test_notebook_05_reuses_them_and_leaves_them_byte_identical(self, copy):
        self.without_archive(copy)
        before = cache_files(copy)
        namespace = execute(NB05, copy)
        assert len(namespace["indices"][config(copy).site_names[0]]) == N
        assert cache_files(copy) == before

    def test_notebook_06_reaches_its_training_guard(self, copy):
        self.without_archive(copy)
        with pytest.raises(RuntimeError, match="no checkpoint at"):
            execute(NB06, copy)

    def test_neither_cache_nor_archive_names_both(self, copy):
        self.without_archive(copy)
        shutil.rmtree(self.cache_dir(copy))
        with pytest.raises(FileNotFoundError, match="no usable processed cache.*no raw archive"):
            execute(NB05, copy)

    def test_a_rejected_cache_survives_even_with_the_archive_present(self, copy):
        self.edit_manifest(copy, cohort_fingerprint="0" * 16)
        before = cache_files(copy)
        with pytest.raises(CacheError, match="left untouched.*different cohort"):
            execute(NB05, copy)
        assert cache_files(copy) == before

    def test_shards_without_a_manifest_are_not_overwritten(self, copy):
        (self.cache_dir(copy) / "manifest.json").unlink()
        before = cache_files(copy)
        with pytest.raises(CacheError, match="left untouched.*not a complete cache"):
            execute(NB05, copy)
        assert cache_files(copy) == before

    def test_rebuilding_needs_an_explicit_choice(self, copy):
        self.edit_manifest(copy, cohort_fingerprint="0" * 16)
        execute(NB05, copy, replace={"ALLOW_CACHE_REBUILD = False": "ALLOW_CACHE_REBUILD = True"})
        assert json.loads((self.cache_dir(copy) / "manifest.json").read_text())[
            "cohort_fingerprint"] != "0" * 16

    def test_a_moved_cohort_hash_is_refused_until_pinned(self, copy):
        self.without_archive(copy)
        self.edit_manifest(copy, config_hash="a1b2c3d4e5f6")
        with pytest.raises(CacheError, match="posthoc.source_hashes.cohort"):
            execute(NB05, copy)

        path = copy / "config" / "study_config.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["posthoc"]["source_hashes"]["cohort"] = "a1b2c3d4e5f6"
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        assert execute(NB05, copy)["indices"]

    def test_a_pin_does_not_excuse_a_different_cohort(self, copy):
        self.without_archive(copy)
        self.edit_manifest(copy, config_hash="a1b2c3d4e5f6", cohort_fingerprint="0" * 16)
        path = copy / "config" / "study_config.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["posthoc"]["source_hashes"]["cohort"] = "a1b2c3d4e5f6"
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        with pytest.raises(CacheError, match="different cohort"):
            execute(NB05, copy)

    def test_one_changed_image_is_found(self, copy):
        self.without_archive(copy)
        shard = self.cache_dir(copy) / "shard_0000.npy"
        pixels = np.load(shard)
        pixels[N // 2, 0, 0] += 1
        np.save(shard, pixels)
        with pytest.raises(AssertionError, match="cache verification failed"):
            execute(NB05, copy)

    def test_a_different_image_size_is_refused(self, copy):
        self.without_archive(copy)
        self.edit_manifest(copy, image_size=SIZE * 2)
        with pytest.raises(CacheError, match="image_size"):
            execute(NB05, copy)

    def test_moved_folds_are_refused(self, copy):
        self.without_archive(copy)
        cfg = config(copy)
        path = cfg.drive_path("splits") / f"folds_{cfg.split_hash}.parquet"
        folds = pd.read_parquet(path)
        folds.loc[folds.index[0], "fold"] = (folds["fold"].iloc[0] + 1) % cfg.n_folds
        folds.to_parquet(path, index=False)
        with pytest.raises(RuntimeError, match="notebook 04"):
            execute(NB05, copy)
