"""Run the real cells of notebooks 08, 09 and 11 on a small synthetic artifact tree.

Checkpoint loading, inference and the image cache are stubbed; the inference stub returns
what each fold's model really scored. Every number here is synthetic.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("torch", reason="notebooks 08 and 09 import the training module")

from pxr.config import load_config  # noqa: E402
from pxr.data.splits import (  # noqa: E402
    assign_folds,
    fold_membership,
    membership_fingerprint,
    split_fingerprint,
)
from pxr.provenance import ProvenanceError  # noqa: E402
from pxr.stats.calibration import (  # noqa: E402
    CalibrationError,
    apply_calibration,
    calibrate_fold,
)

REPO = Path(__file__).resolve().parent.parent
NB08 = "08_calibrate_and_threshold"
NB09 = "09_primary_analysis"
NB11 = "11_posthoc_analyses"
N = 4000
MODEL_SCORES = "model_scores.parquet"
# Base prevalence, AP penalty on the logit, and tier. Consolidation has no AP effect.
SPEC = {
    "Atelectasis": (.35, .60, "primary"),
    "Cardiomegaly": (.30, .50, "primary"),
    "Consolidation": (.25, .00, "primary"),
    "Edema": (.28, .60, "primary"),
    "Pneumonia": (.12, .20, "exploratory"),
    "Pneumothorax": (.06, .30, "descriptive"),
    "Pleural Effusion": (.33, .70, "primary"),
    "No Finding": (.30, -.10, "exploratory"),
}


def write_config(root: Path, **posthoc) -> None:
    data = yaml.safe_load((REPO / "config" / "study_config.yaml").read_text(encoding="utf-8"))
    data["paths"]["drive_root"] = (root / "drive").as_posix()
    data["analysis"]["bootstrap"]["replicates"] = 100
    data["posthoc"]["auroc_bootstrap_replicates"] = 100
    data["posthoc"].update(posthoc)
    (root / "config").mkdir(parents=True, exist_ok=True)
    (root / "config" / "study_config.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def config(root: Path):
    return load_config(root / "config" / "study_config.yaml")


def outputs(root: Path, key: str) -> Path:
    return root / "drive" / config(root).paths[key]


def build_tree(root: Path) -> None:
    write_config(root)
    cfg = config(root)
    site = cfg.training_sites[0]
    for key in ("cohorts", "splits", "scores", "analysis", "models"):
        outputs(root, key).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    age = rng.integers(18, 100, N).astype(float)
    view = np.where(rng.random(N) < 1 / (1 + np.exp(-.03 * (age - 60) - .5)), "AP", "PA")
    is_ap = view == "AP"
    cohort = pd.DataFrame({
        "patient_id": [f"p{i:05d}" for i in range(N)],
        "image_id": [f"i{i:05d}" for i in range(N)],
        "site": site, "view": view, "age": age,
        "sex": np.where(rng.random(N) < .47, "Female", "Male"),
    })
    latent = {}
    for label, (prevalence, _, _) in SPEC.items():
        truth = (rng.random(N) < prevalence + .08 * is_ap).astype(float)
        latent[label] = truth
        masked = (rng.random(N) < np.where(is_ap, .5, .75)) & (
            (truth == 0) | (rng.random(N) < .35))
        cohort[label] = np.where(masked, np.nan, truth)
    cohort.to_parquet(outputs(root, "cohorts") / cfg.artifact_name("cohort", site=site),
                      index=False)

    folds = assign_folds(cohort.fillna({"Cardiomegaly": -1}), is_training_site=True,
                         stratify_by=cfg.stratify_by, n_folds=cfg.n_folds,
                         seed=cfg.splits["seed"])[["patient_id", "fold"]]
    folds.assign(site=site).to_parquet(
        outputs(root, "splits") / f"folds_{cfg.split_hash}.parquet", index=False)
    assigned = cohort.merge(folds, on="patient_id", how="left")
    split = split_fingerprint(assigned, site=site)

    def scored(fold: int, keep: np.ndarray) -> pd.DataFrame:
        noise = np.random.default_rng(100 + fold)
        frame = pd.DataFrame({
            label: 1 / (1 + np.exp(-2 * (1.5 * latent[label] - penalty * is_ap - 1
                                         + noise.normal(0, 1, N))))
            for label, (_, penalty, _) in SPEC.items()})[keep]
        frame.insert(0, "image_id", cohort["image_id"].to_numpy()[keep])
        frame.insert(0, "patient_id", cohort["patient_id"].to_numpy()[keep])
        return frame.assign(fold=fold)

    rows, oof, val, models = [], [], [], []
    for fold in range(cfg.n_folds):
        role = fold_membership(fold, assigned, stratify_by=cfg.stratify_by,
                               val_stratify_by=cfg.val_stratify_by, n_folds=cfg.n_folds,
                               val_fraction=cfg.val_fraction,
                               min_val_stratum=cfg.min_val_stratum, seed=cfg.splits["seed"])
        member = membership_fingerprint(role, assigned, fold=fold, site=site)
        rows.append({"site": site, "fold": fold, "split_fingerprint": split,
                     "membership_fingerprint": member})
        roles = np.asarray(role)
        models.append(scored(fold, np.ones(N, dtype=bool)))
        oof.append(scored(fold, roles == "test"))
        val.append(scored(fold, roles == "val").assign(
            split_fingerprint=split, membership_fingerprint=member))
    pd.concat(models, ignore_index=True).to_parquet(root / MODEL_SCORES, index=False)
    pd.DataFrame(rows).to_csv(
        outputs(root, "splits") / f"fingerprints_{cfg.split_hash}.csv", index=False)
    scores = outputs(root, "scores")
    pd.concat(oof, ignore_index=True).to_parquet(
        scores / f"oof_{site}_{cfg.model_hash}.parquet", index=False)
    pd.concat(val, ignore_index=True).to_parquet(
        scores / f"val_{site}_{cfg.model_hash}.parquet", index=False)
    pd.DataFrame({"label": list(SPEC), "tier": [spec[2] for spec in SPEC.values()]}).to_csv(
        outputs(root, "analysis") / f"label_tiers_{cfg.analysis_hash}.csv", index=False)


def execute(name: str, root: Path, *, replace: dict[str, str] | None = None) -> dict:
    """Run a notebook from its first ``load_config`` cell and return its namespace."""
    cells = json.loads((REPO / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in cells["cells"] if c["cell_type"] == "code"]
    start = next(i for i, text in enumerate(code) if "load_config(" in text)
    namespace = {"REPO": root.as_posix(), "__name__": "__main__"}
    truth = pd.read_parquet(root / MODEL_SCORES)

    def model_output(model, frame, *_, **__):
        block = truth[truth["fold"] == model].drop(columns="fold")
        return frame[["patient_id"]].merge(block, on="patient_id", how="left")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("pxr.model.train.load_checkpoint", lambda *a, **k: (k["fold"], None))
        patch.setattr("pxr.model.train.predict", model_output)
        patch.setattr("pxr.data.cache.load_cache", lambda *a, **k: None)
        patch.setattr("shutil.copytree", lambda *a, **k: None)
        for text in code[start:]:
            for old, new in (replace or {}).items():
                text = text.replace(old, new)
            exec(compile(text, name, "exec"), namespace)
    return namespace


def clone(source: Path, target: Path, **posthoc) -> Path:
    shutil.copytree(source / "drive", target / "drive")
    shutil.copy(source / MODEL_SCORES, target / MODEL_SCORES)
    write_config(target, **posthoc)
    return target


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    root = tmp_path_factory.mktemp("drive_tree")
    build_tree(root)
    execute(NB08, root)
    execute(NB09, root)
    execute(NB11, root)
    return root


def score_file(root: Path, kind: str) -> Path:
    cfg = config(root)
    return outputs(root, "scores") / f"{kind}_{cfg.training_sites[0]}_{cfg.model_hash}.parquet"


def decisions_file(root: Path) -> Path:
    cfg = config(root)
    name = f"decisions_{cfg.training_sites[0]}_global_{cfg.model_hash}.parquet"
    return outputs(root, "scores") / name


def rewrite(path: Path, change) -> None:
    change(pd.read_parquet(path)).to_parquet(path, index=False)


def permute_ids(frame: pd.DataFrame) -> pd.DataFrame:
    out, rng = frame.copy(), np.random.default_rng(0)
    for _, rows in out.groupby("fold"):
        out.loc[rows.index, "patient_id"] = rng.permutation(rows["patient_id"].to_numpy())
    return out


def rotate_fold(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(fold=(frame["fold"] + 1) % 5)


def table(root: Path, stem: str, scope: str = "analysis") -> pd.DataFrame:
    cfg = config(root)
    return pd.read_csv(outputs(root, "posthoc") / f"{stem}_{cfg.source_hash(scope)}.csv")


class TestTheChainRuns:
    def test_each_notebook_leaves_its_outputs(self, tree):
        cfg = config(tree)
        scores = sorted(p.name for p in outputs(tree, "scores").glob("decisions_*"))
        assert len(scores) == 2
        assert len(list(outputs(tree, "calibration").glob("calibration_*.csv"))) == 2
        for stem in ("acquisition_gaps", "fold_gaps", "threshold_sensitivity", "view_metrics"):
            assert (outputs(tree, "posthoc") / f"{stem}_{cfg.analysis_hash}.csv").exists()

    def test_the_rebuilt_primary_decisions_match_with_nothing_flipped(self, tree):
        assert table(tree, "primary_decision_flips", "model")["flips"].sum() == 0

    def test_a_disparity_is_found_where_one_was_planted(self, tree):
        gaps = table(tree, "acquisition_gaps").set_index("label")
        assert gaps.loc["Pleural Effusion", "disparity_detected"]
        assert not gaps.loc["Consolidation", "disparity_detected"]

    def test_no_notebook_writes_into_the_analysis_directory(self, tree):
        names = [p.name for p in outputs(tree, "analysis").iterdir()]
        assert len(names) == 1 and names[0].startswith("label_tiers_")


class TestSensitivityTableObeysTheHierarchy:
    def test_an_undetected_disparity_reports_no_verdict(self, tree):
        rows = table(tree, "threshold_sensitivity")
        primary = rows[rows.label.isin(table(tree, "acquisition_gaps").query(
            "tier == 'primary'").label)]
        undetected = primary[~primary.disparity_detected.astype(bool)]
        assert len(undetected)
        assert set(undetected.reading) == {"no disparity to interpret"}

    def test_the_table_carries_positivity_and_its_own_correction(self, tree):
        rows = table(tree, "threshold_sensitivity")
        assert {"positivity_ok", "p_value", "p_holm_within_target", "reading"} <= set(rows)

    def test_labels_outside_the_family_are_not_read(self, tmp_path, tree):
        root = clone(tree, tmp_path, manuscript_primary_labels=["Pneumonia"])
        execute(NB11, root)
        rows = table(root, "threshold_sensitivity")
        assert set(rows[rows.label == "Pneumonia"].reading) == {"outside the primary family"}


class TestPlantedFailuresAreRefused:
    def test_stale_validation_stamps(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        cfg = config(root)
        path = outputs(root, "scores") / f"val_{cfg.training_sites[0]}_{cfg.model_hash}.parquet"
        pd.read_parquet(path).assign(split_fingerprint="STALE").to_parquet(path, index=False)
        with pytest.raises(ProvenanceError, match="validation scores carry split"):
            execute(NB11, root)

    def test_out_of_fold_scores_from_another_partition(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        cfg = config(root)
        path = outputs(root, "scores") / f"oof_{cfg.training_sites[0]}_{cfg.model_hash}.parquet"
        frame = pd.read_parquet(path)
        frame["fold"] = (frame["fold"] + 1) % cfg.n_folds
        frame.to_parquet(path, index=False)
        with pytest.raises(ProvenanceError, match="carry a fold"):
            execute(NB11, root)

    def test_a_saved_decision_the_rebuild_cannot_reproduce(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        cfg = config(root)
        site = cfg.training_sites[0]
        path = outputs(root, "scores") / f"decisions_{site}_global_{cfg.model_hash}.parquet"
        frame = pd.read_parquet(path)
        frame.loc[frame.index[:20], "Pneumonia_predicted"] = (
            1 - frame.loc[frame.index[:20], "Pneumonia_predicted"])
        frame.to_parquet(path, index=False)
        with pytest.raises(ProvenanceError, match="does not reproduce"):
            execute(NB11, root)
        flips = table(root, "primary_decision_flips", "model").set_index("label")
        assert flips.loc["Pneumonia", "flips"] == 20

    def test_a_named_disease_the_analysis_never_tested(self, tmp_path, tree):
        root = clone(tree, tmp_path, manuscript_primary_labels=[
            "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pneumothorax"])
        with pytest.raises(ProvenanceError, match="no p-value for .*Pneumothorax"):
            execute(NB11, root)


class TestHeldOutRowsAreOnePerPatient:
    def test_notebook_09_refuses_duplicated_positives(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(decisions_file(root), lambda d: pd.concat(
            [d, d[d["Edema_true"] == 1]], ignore_index=True))
        with pytest.raises(ProvenanceError, match="more than once"):
            execute(NB09, root)

    def test_notebook_09_refuses_removed_patients(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(decisions_file(root), lambda d: d[~(
            (d["Edema_true"] == 1) & (d["view"] == "PA") & (d["Edema_predicted"] == 0))])
        with pytest.raises(ProvenanceError, match="do not cover"):
            execute(NB09, root)

    def test_notebook_09_refuses_validation_rows_as_held_out(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        cfg = config(root)
        labels = cfg.analysis_labels
        truth = pd.read_parquet(outputs(root, "cohorts") / cfg.artifact_name(
            "cohort", site=cfg.training_sites[0]))
        truth = truth[["patient_id", "view", "sex", "age", *labels]].rename(
            columns={label: f"{label}_true" for label in labels})
        val = pd.read_parquet(score_file(root, "val")).rename(
            columns={label: f"{label}_score" for label in labels}).merge(truth, on="patient_id")
        pd.concat([apply_calibration(block, calibrate_fold(block, labels, fold=fold), labels)
                   for fold, block in val.groupby("fold")], ignore_index=True).to_parquet(
            decisions_file(root), index=False)
        with pytest.raises(ProvenanceError, match="more than once"):
            execute(NB09, root)

    def test_notebook_09_refuses_rotated_folds(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(decisions_file(root), rotate_fold)
        with pytest.raises(ProvenanceError, match="carry a fold"):
            execute(NB09, root)

    def test_notebooks_08_and_11_refuse_duplicated_scores(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "oof"), lambda d: pd.concat([d, d.iloc[:50]], ignore_index=True))
        for name in (NB08, NB11):
            with pytest.raises(ProvenanceError, match="more than once"):
                execute(name, root)


class TestScoresAreTiedToTheCheckpoints:
    def test_every_fold_is_rescored_within_tolerance(self, tree):
        checks = table(tree, "rescore_check", "model")
        assert set(checks.fold) == set(range(5))
        assert set(checks.scores) == {"oof", "val"}
        assert checks.max_abs_difference.max() == 0

    def test_permuted_patient_ids_are_refused(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "oof"), permute_ids)
        with pytest.raises(ProvenanceError, match="do not match the checkpoints"):
            execute(NB11, root)
        checks = table(root, "rescore_check", "model")
        assert checks[checks.scores == "oof"].max_abs_difference.min() > 0.01

    def test_scores_from_another_model_are_refused(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "val"), lambda d: d.assign(Edema=d["Edema"] ** 1.5))
        with pytest.raises(ProvenanceError, match="do not match the checkpoints"):
            execute(NB11, root)

    def test_a_shift_inside_the_tolerance_falls_to_the_decision_check(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "val"), lambda d: d.assign(
            Edema=(d["Edema"] + 0.001).clip(upper=1)))
        with pytest.raises(ProvenanceError, match="does not reproduce"):
            execute(NB11, root)
        assert 0 < table(root, "rescore_check", "model").max_abs_difference.max() <= 0.01

    def test_skipping_says_so(self, tmp_path, tree, capsys):
        root = clone(tree, tmp_path, rescore_patients_per_fold=0)
        execute(NB11, root)
        assert "RESCORING SKIPPED" in capsys.readouterr().out


class TestBadScoresNeverBecomeMisses:
    def test_nan_scores_stop_notebook_08(self, tmp_path, tree):
        root = clone(tree, tmp_path)

        def blank(frame):
            frame.loc[frame.index[::10], "Edema"] = np.nan
            return frame

        rewrite(score_file(root, "oof"), blank)
        with pytest.raises(CalibrationError, match="not probabilities"):
            execute(NB08, root)


class TestValidationBelongsToItsModel:
    def fingerprints(self, root):
        cfg = config(root)
        table_ = pd.read_csv(outputs(root, "splits") / f"fingerprints_{cfg.split_hash}.csv")
        return table_.set_index("fold")["membership_fingerprint"]

    def test_rotated_fold_and_stamp_are_refused(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        recorded = self.fingerprints(root)

        def rotate(frame):
            moved = rotate_fold(frame)
            return moved.assign(membership_fingerprint=moved["fold"].map(recorded))

        rewrite(score_file(root, "val"), rotate)
        with pytest.raises(CalibrationError, match="both validation and held-out"):
            execute(NB08, root)

    def test_a_relabelled_fold_is_not_reused(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "val"), rotate_fold)
        with pytest.raises(AttributeError):  # inference is stubbed, so nothing refills it
            execute(NB08, root)
        kept = list((outputs(root, "scores") / "quarantine").iterdir())
        assert len(kept) == 1 and kept[0].name.startswith("val_")


class TestNotebook08Reruns:
    def test_a_finished_run_is_never_replaced(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        with pytest.raises(ProvenanceError, match="refusing to overwrite"):
            execute(NB08, root, replace={"RECOVER_PARTIAL_RUN = False":
                                         "RECOVER_PARTIAL_RUN = True"})

    def orphaned(self, tmp_path, tree) -> Path:
        """The state the original crash left: one decisions file and nothing else."""
        root = clone(tree, tmp_path)
        cfg = config(root)
        site = cfg.training_sites[0]
        (outputs(root, "scores") / f"decisions_{site}_view_{cfg.model_hash}.parquet").unlink()
        for path in outputs(root, "calibration").glob("calibration_*.csv"):
            path.unlink()
        return root

    def test_a_partial_run_stops_and_says_how_to_recover(self, tmp_path, tree):
        with pytest.raises(ProvenanceError, match="stopped while writing"):
            execute(NB08, self.orphaned(tmp_path, tree))

    def test_recovery_keeps_the_orphan_and_finishes(self, tmp_path, tree):
        root = self.orphaned(tmp_path, tree)
        execute(NB08, root, replace={"RECOVER_PARTIAL_RUN = False":
                                     "RECOVER_PARTIAL_RUN = True"})
        assert len(list((outputs(root, "scores") / "quarantine").iterdir())) == 1
        assert len(list(outputs(root, "calibration").glob("calibration_*.csv"))) == 2

    def test_unverifiable_validation_scores_are_moved_not_deleted(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        cfg = config(root)
        path = outputs(root, "scores") / f"val_{cfg.training_sites[0]}_{cfg.model_hash}.parquet"
        pd.read_parquet(path).assign(split_fingerprint="STALE").to_parquet(path, index=False)
        with pytest.raises(AttributeError):  # inference is stubbed, so nothing refills it
            execute(NB08, root)
        kept = list((outputs(root, "scores") / "quarantine").iterdir())
        assert len(kept) == 1 and kept[0].name.startswith("val_")


class TestPinnedHashes:
    def test_outputs_separate_what_was_read_from_what_computed_them(self, tmp_path, tree):
        cfg = config(tree)
        pins = {"cohort": "a" * 12, "split": "b" * 12, "model": "c" * 12, "analysis": "d" * 12}
        root = clone(tree, tmp_path, source_hashes=pins)
        shutil.rmtree(outputs(root, "posthoc"))
        current = {getattr(cfg, f"{scope}_hash"): pin for scope, pin in pins.items()}
        for path in [p for p in (root / "drive").rglob("*") if p.is_file()]:
            for old, new in current.items():
                if old in path.name:
                    path.rename(path.with_name(path.name.replace(old, new)))
        execute(NB09, root)
        row = table(root, "acquisition_gaps").iloc[0]
        assert row["source_analysis_hash"] == pins["analysis"]
        assert row["analysis_hash"] == cfg.analysis_hash
        assert row["source_model_hash"] == pins["model"]
        assert row["model_hash"] == cfg.model_hash

        execute(NB11, root)
        record = pd.read_csv(outputs(root, "posthoc") / "run_provenance.csv").set_index("scope")
        assert record.loc["analysis", "source_hash"] == pins["analysis"]
        assert record.loc["analysis", "computed_under_hash"] == cfg.analysis_hash


class TestRunsRecordTheirEnvironment:
    def test_results_carry_the_bootstrap_seed(self, tree):
        assert set(table(tree, "acquisition_gaps")["bootstrap_seed"]) == {42}

    def test_versions_are_saved_beside_the_results(self, tree):
        saved = list(outputs(tree, "posthoc").glob("run_environment_*.csv"))
        assert len(saved) == 1
        items = set(pd.read_csv(saved[0])["item"])
        assert {"python", "numpy", "pandas", "bootstrap_seed", "bootstrap_replicates"} <= items
