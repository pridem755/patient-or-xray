"""Run the real cells of notebooks 06, 07 and 08 on a small synthetic artifact tree.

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

pytest.importorskip("torch", reason="notebooks 06 and 07 import the training module")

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
NB06 = "06_calibrate_and_threshold"
NB07 = "07_primary_analysis"
NB08 = "08_posthoc_analyses"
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
    data["posthoc"].update(contrast_bootstrap_replicates=150, power_stability_seeds=3,
                           power_stability_replicates=1000)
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
    execute(NB06, root)
    execute(NB07, root)
    execute(NB08, root)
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


class TestSupplementaryOutputs:
    """New supplementary outputs exist, keep their populations apart and leave the primary alone."""

    def test_the_primary_columns_reproduce_the_original_run(self, tree):
        comparison = pd.read_csv(outputs(tree, "posthoc") / "numerical_comparison.csv") \
            if (outputs(tree, "posthoc") / "numerical_comparison.csv").exists() else None
        gaps = table(tree, "acquisition_gaps")
        assert (gaps.raw_wald_ci_low == gaps.raw_ci_low).all()
        assert (gaps.raw_ci_method == "wald_unpooled").all()
        assert comparison is None or comparison.match.all()

    def test_bootstrap_raw_interval_is_tied_to_its_own_population(self, tree):
        gaps = table(tree, "acquisition_gaps")
        assert "raw_bootstrap_ci_low" not in gaps
        assert {"raw_complete_bootstrap_ci_low", "gap_raw_complete",
                "raw_populations_identical", "std_ci_population"} <= set(gaps)
        identical = gaps.raw_populations_identical.astype(bool)
        assert ((gaps.n_PA_complete <= gaps.n_PA) & (gaps.n_AP_complete <= gaps.n_AP)).all()
        assert (identical == ((gaps.n_PA == gaps.n_PA_complete)
                              & (gaps.n_AP == gaps.n_AP_complete))).all()

    def test_standardised_arm_rates_difference_is_the_standardised_gap(self, tree):
        gaps = table(tree, "acquisition_gaps")
        assert np.allclose(gaps.fnr_std_AP - gaps.fnr_std_PA, gaps.gap_standardised,
                           rtol=0, atol=1e-12)

    def test_descriptive_labels_carry_no_p_value(self, tree):
        rows = table(tree, "descriptive_gaps")
        assert set(rows.label) == {"Pneumothorax"}
        assert "p_value" not in rows and "p_adjusted" not in rows
        assert "Pneumothorax" not in set(table(tree, "acquisition_gaps").label)

    def test_bonferroni_lane_is_wider_and_separate(self, tree):
        rows = table(tree, "multiplicity_sensitivity").set_index("label")
        gaps = table(tree, "acquisition_gaps").set_index("label").loc[rows.index]
        assert (rows.ci_level > 0.95).all()
        assert (rows.raw_wald_ci_low <= gaps.raw_ci_low + 1e-12).all()
        assert (rows.status == "supplementary post hoc").all()

    def test_aggregate_counts_rebuild_the_standardised_population(self, tree):
        counts = table(tree, "aggregate_counts_by_cell")
        gaps = table(tree, "acquisition_gaps").set_index("label")
        edema = counts[counts.label == "Edema"].groupby("view").n_positive.sum()
        assert edema["AP"] == gaps.loc["Edema", "n_AP_complete"]

    def test_arm_contrast_and_view_contrasts(self, tree):
        contrast = table(tree, "calibration_arm_contrast")
        assert (contrast.first_arm == "global").all() and len(contrast)
        # CSV serialisation can move the last bit, so equality is checked to 1e-12
        assert np.allclose(contrast.delta_signed, contrast.gap_second - contrast.gap_first,
                           rtol=0, atol=1e-12)
        view = table(tree, "view_contrasts")
        assert set(view.metric) == {"auroc", "auprc", "fpr"}
        assert (view.status == "secondary").all()

    def test_threshold_tables_carry_magnitude_and_view_rates(self, tree):
        rows = table(tree, "threshold_sensitivity")
        assert {"magnitude_change", "magnitude_ci_low", "magnitude_ci_high"} <= set(rows)
        rates = table(tree, "threshold_view_metrics")
        assert set(rates.target_sensitivity) == {0.85, 0.9, 0.95}
        assert {"sensitivity", "specificity", "fnr", "fpr"} <= set(rates)

    def test_power_and_fold_summaries(self, tree):
        power = table(tree, "power_stability")
        assert (power.seeds == 3).all() and "tier" in power
        folds = table(tree, "fold_summary")
        assert set(folds.fold) == set(range(5)) and "threshold" in folds

    def test_cohort_tables_and_missing_label_file_is_reported(self, tree):
        checks = table(tree, "label_status_checks", "cohort")
        assert checks.status.iloc[0] == "not found"
        summary = table(tree, "cohort_by_view_summary", "cohort").set_index("view")
        assert summary.loc["all", "n_patients"] == N

    def test_publication_outputs_and_manifest(self, tree):
        cfg = config(tree)
        posthoc = outputs(tree, "posthoc")
        for stem in ("figure_2_gaps", "figure_3_magnitude",
                     "figure_4_sensitivity_specificity"):
            assert (posthoc / f"{stem}_{cfg.analysis_hash}.png").stat().st_size > 0
        primary = [label for label, spec in SPEC.items() if spec[2] == "primary"]
        assert sorted(table(tree, "table_2_primary").disease) == sorted(primary)
        manifest = json.loads((posthoc / f"reproducibility_manifest_{cfg.analysis_hash}.json")
                              .read_text(encoding="utf-8"))
        assert manifest["hashes"]["analysis"] == cfg.analysis_hash
        assert manifest["supplementary_settings"]["power_stability_seeds"] == 3
        assert all(row["sha256"] for row in manifest["outputs"])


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
        execute(NB08, root)
        rows = table(root, "threshold_sensitivity")
        assert set(rows[rows.label == "Pneumonia"].reading) == {"outside the primary family"}


class TestPlantedFailuresAreRefused:
    def test_stale_validation_stamps(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        cfg = config(root)
        path = outputs(root, "scores") / f"val_{cfg.training_sites[0]}_{cfg.model_hash}.parquet"
        pd.read_parquet(path).assign(split_fingerprint="STALE").to_parquet(path, index=False)
        with pytest.raises(ProvenanceError, match="validation scores carry split"):
            execute(NB08, root)

    def test_out_of_fold_scores_from_another_partition(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        cfg = config(root)
        path = outputs(root, "scores") / f"oof_{cfg.training_sites[0]}_{cfg.model_hash}.parquet"
        frame = pd.read_parquet(path)
        frame["fold"] = (frame["fold"] + 1) % cfg.n_folds
        frame.to_parquet(path, index=False)
        with pytest.raises(ProvenanceError, match="carry a fold"):
            execute(NB08, root)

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
            execute(NB08, root)
        flips = table(root, "primary_decision_flips", "model").set_index("label")
        assert flips.loc["Pneumonia", "flips"] == 20

    def test_a_named_disease_the_analysis_never_tested(self, tmp_path, tree):
        root = clone(tree, tmp_path, manuscript_primary_labels=[
            "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pneumothorax"])
        with pytest.raises(ProvenanceError, match="no p-value for .*Pneumothorax"):
            execute(NB08, root)


class TestHeldOutRowsAreOnePerPatient:
    def test_notebook_07_refuses_duplicated_positives(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(decisions_file(root), lambda d: pd.concat(
            [d, d[d["Edema_true"] == 1]], ignore_index=True))
        with pytest.raises(ProvenanceError, match="more than once"):
            execute(NB07, root)

    def test_notebook_07_refuses_removed_patients(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(decisions_file(root), lambda d: d[~(
            (d["Edema_true"] == 1) & (d["view"] == "PA") & (d["Edema_predicted"] == 0))])
        with pytest.raises(ProvenanceError, match="do not cover"):
            execute(NB07, root)

    def test_notebook_07_refuses_validation_rows_as_held_out(self, tmp_path, tree):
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
            execute(NB07, root)

    def test_notebook_07_refuses_rotated_folds(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(decisions_file(root), rotate_fold)
        with pytest.raises(ProvenanceError, match="carry a fold"):
            execute(NB07, root)

    def test_notebooks_06_and_08_refuse_duplicated_scores(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "oof"), lambda d: pd.concat([d, d.iloc[:50]], ignore_index=True))
        for name in (NB06, NB08):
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
            execute(NB08, root)
        checks = table(root, "rescore_check", "model")
        assert checks[checks.scores == "oof"].max_abs_difference.min() > 0.01

    def test_scores_from_another_model_are_refused(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "val"), lambda d: d.assign(Edema=d["Edema"] ** 1.5))
        with pytest.raises(ProvenanceError, match="do not match the checkpoints"):
            execute(NB08, root)

    def test_a_shift_inside_the_tolerance_falls_to_the_decision_check(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "val"), lambda d: d.assign(
            Edema=(d["Edema"] + 0.001).clip(upper=1)))
        with pytest.raises(ProvenanceError, match="does not reproduce"):
            execute(NB08, root)
        assert 0 < table(root, "rescore_check", "model").max_abs_difference.max() <= 0.01

    def test_skipping_says_so(self, tmp_path, tree, capsys):
        root = clone(tree, tmp_path, rescore_patients_per_fold=0)
        execute(NB08, root)
        assert "RESCORING SKIPPED" in capsys.readouterr().out


class TestBadScoresNeverBecomeMisses:
    def test_nan_scores_stop_notebook_06(self, tmp_path, tree):
        root = clone(tree, tmp_path)

        def blank(frame):
            frame.loc[frame.index[::10], "Edema"] = np.nan
            return frame

        rewrite(score_file(root, "oof"), blank)
        with pytest.raises(CalibrationError, match="not probabilities"):
            execute(NB06, root)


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
            execute(NB06, root)

    def test_a_relabelled_fold_is_not_reused(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(score_file(root, "val"), rotate_fold)
        with pytest.raises(AttributeError):  # inference is stubbed, so nothing refills it
            execute(NB06, root)
        kept = list((outputs(root, "scores") / "quarantine").iterdir())
        assert len(kept) == 1 and kept[0].name.startswith("val_")


class TestNotebook08Reruns:
    RECOVER = {"RECOVER_PARTIAL_RUN = False": "RECOVER_PARTIAL_RUN = True"}

    @staticmethod
    def saved(root) -> dict[str, bytes]:
        cfg = config(root)
        found = [*outputs(root, "scores").glob(f"decisions_*_{cfg.model_hash}.parquet"),
                 *outputs(root, "calibration").glob(f"calibration_*_{cfg.model_hash}.csv")]
        assert len(found) == 4
        return {path.name: path.read_bytes() for path in found}

    @staticmethod
    def calibration_file(root, arm="view") -> Path:
        cfg = config(root)
        name = f"calibration_{cfg.training_sites[0]}_{arm}_{cfg.model_hash}.csv"
        return outputs(root, "calibration") / name

    @pytest.mark.parametrize("replace", [None, RECOVER])
    def test_a_finished_run_is_reused_and_never_replaced(self, tmp_path, tree, replace):
        root = clone(tree, tmp_path)
        before = self.saved(root)
        execute(NB06, root, replace=replace)
        assert self.saved(root) == before
        assert not (outputs(root, "scores") / "quarantine").exists()

    def test_older_calibration_files_without_the_view_columns_are_reused(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        for arm in ("global", "view"):
            path = self.calibration_file(root, arm)
            pd.read_csv(path).drop(columns=["view_fallback", "view_fallback_reason"]).to_csv(
                path, index=False)
        before = self.saved(root)
        execute(NB06, root)
        assert self.saved(root) == before

    @pytest.mark.parametrize("cut", ["csv", "parquet"])
    def test_a_crash_in_the_last_write_stops_and_changes_nothing(self, tmp_path, tree, cut):
        root = clone(tree, tmp_path)
        path = self.interrupted(root, cut)
        before = self.saved(root)
        with pytest.raises(ProvenanceError, match="damaged"):
            execute(NB06, root)
        assert self.saved(root) == before and path.exists()

    @pytest.mark.parametrize("cut", ["csv", "parquet"])
    def test_recovery_moves_only_the_damaged_arm_aside(self, tmp_path, tree, cut):
        root = clone(tree, tmp_path)
        whole = {name: data for name, data in self.saved(root).items() if "_global_" in name}
        self.interrupted(root, cut)
        execute(NB06, root, replace=self.RECOVER)
        after = self.saved(root)
        assert {name: after[name] for name in whole} == whole
        kept = list((outputs(root, "scores") / "quarantine").iterdir())
        assert len(kept) == 2 and all("_view_" in path.name for path in kept)
        execute(NB06, root)

    def interrupted(self, root, cut) -> Path:
        cfg = config(root)
        name = f"decisions_{cfg.training_sites[0]}_view_{cfg.model_hash}.parquet"
        path = self.calibration_file(root) if cut == "csv" else outputs(root, "scores") / name
        data = path.read_bytes()
        path.write_bytes(data[:len(data) // 2])
        return path

    @pytest.mark.parametrize("replace", [None, RECOVER])
    def test_a_whole_file_that_differs_is_never_moved(self, tmp_path, tree, replace):
        root = clone(tree, tmp_path)
        path = self.calibration_file(root)
        frame = pd.read_csv(path)
        frame.assign(threshold=frame["threshold"] + 0.01).to_csv(path, index=False)
        before = self.saved(root)
        with pytest.raises(ProvenanceError, match="differ from this run"):
            execute(NB06, root, replace=replace)
        assert self.saved(root) == before
        assert not (outputs(root, "scores") / "quarantine").exists()

    def test_one_changed_decision_is_found(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        label = f"{next(iter(SPEC))}_predicted"

        def flip(frame):
            frame.loc[frame.index[0], label] = 1 - frame[label].iloc[0]
            return frame

        rewrite(decisions_file(root), flip)
        with pytest.raises(ProvenanceError, match="differ from this run"):
            execute(NB06, root)

    def test_decisions_from_another_partition_are_found(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(decisions_file(root), lambda f: f.assign(split_fingerprint="STALE"))
        with pytest.raises(ProvenanceError, match="differ from this run"):
            execute(NB06, root)

    def test_a_missing_patient_is_damage_not_a_clean_run(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        rewrite(decisions_file(root), lambda f: f.iloc[1:])
        with pytest.raises(ProvenanceError, match="damaged"):
            execute(NB06, root)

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
            execute(NB06, self.orphaned(tmp_path, tree))

    def test_recovery_keeps_the_orphan_and_finishes(self, tmp_path, tree):
        root = self.orphaned(tmp_path, tree)
        execute(NB06, root, replace={"RECOVER_PARTIAL_RUN = False":
                                     "RECOVER_PARTIAL_RUN = True"})
        assert len(list((outputs(root, "scores") / "quarantine").iterdir())) == 1
        assert len(list(outputs(root, "calibration").glob("calibration_*.csv"))) == 2

    OVERWRITE = {"OVERWRITE_DERIVED_OUTPUTS = False": "OVERWRITE_DERIVED_OUTPUTS = True"}

    def outdated(self, tmp_path, tree) -> Path:
        root = clone(tree, tmp_path)
        path = self.calibration_file(root)
        frame = pd.read_csv(path)
        frame.assign(threshold=frame["threshold"] + 0.01).to_csv(path, index=False)
        return root

    def test_overwriting_is_off_unless_chosen(self, tmp_path, tree):
        root = self.outdated(tmp_path, tree)
        before = self.saved(root)
        with pytest.raises(ProvenanceError, match="OVERWRITE_DERIVED_OUTPUTS = True"):
            execute(NB06, root)
        assert self.saved(root) == before

    def test_overwriting_replaces_the_arm_that_differs_and_keeps_the_old_one(
            self, tmp_path, tree):
        root = self.outdated(tmp_path, tree)
        before = self.saved(root)
        execute(NB06, root, replace=self.OVERWRITE)
        after = self.saved(root)

        changed = {name for name in after if after[name] != before[name]}
        name = self.calibration_file(root).name
        assert name in changed and all("_view_" in item for item in changed)
        (archive,) = (outputs(root, "scores") / "replaced").iterdir()
        assert (archive / name).read_bytes() == before[name]
        log = pd.read_csv(archive / "replacement_log.csv")
        assert set(log["file"]) == {item for item in before if "_view_" in item}
        assert log["reason"].str.startswith("different").all()
        execute(NB06, root)

    def test_overwriting_a_matching_run_changes_nothing(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        before = self.saved(root)
        execute(NB06, root, replace=self.OVERWRITE)
        assert self.saved(root) == before
        assert not (outputs(root, "scores") / "replaced").exists()

    def test_overwriting_repairs_a_partial_run_and_archives_what_was_there(
            self, tmp_path, tree):
        root = self.orphaned(tmp_path, tree)
        execute(NB06, root, replace=self.OVERWRITE)
        assert len(self.saved(root)) == 4
        kept = list((outputs(root, "scores") / "replaced").glob("*/decisions_*"))
        assert len(kept) == 1
        execute(NB06, root)

    def test_overwriting_touches_only_this_stage(self, tmp_path, tree):
        root = self.outdated(tmp_path, tree)
        cfg = config(root)
        scores = outputs(root, "scores")
        kept = [*cfg.drive_path("cohorts").glob("*"), *outputs(root, "splits").glob("*"),
                *scores.glob("oof_*"), *scores.glob("val_*")]
        before = {path: path.read_bytes() for path in kept if path.is_file()}
        assert len(before) > 3
        execute(NB06, root, replace=self.OVERWRITE)
        assert {path: path.read_bytes() for path in before} == before

    def test_overwriting_refuses_a_pin_later_notebooks_would_follow(self, tmp_path, tree):
        root = self.outdated(tmp_path, tree)
        path = root / "config" / "study_config.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["posthoc"]["source_hashes"]["model"] = "a1b2c3d4e5f6"
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        before = self.saved(root)
        with pytest.raises(ProvenanceError, match="source_hashes.model"):
            execute(NB06, root, replace=self.OVERWRITE)
        assert self.saved(root) == before

    def test_new_outputs_that_fail_their_checks_replace_nothing(self, tmp_path, tree):
        root = self.outdated(tmp_path, tree)
        before = self.saved(root)
        broken = dict(self.OVERWRITE)
        broken["stamped = {}\n"] = ("calibrations = {key: frame.iloc[1:] "
                                    "for key, frame in calibrations.items()}\nstamped = {}\n")
        with pytest.raises(ProvenanceError, match="new outputs failed"):
            execute(NB06, root, replace=broken)
        assert self.saved(root) == before

    def test_unverifiable_validation_scores_are_moved_not_deleted(self, tmp_path, tree):
        root = clone(tree, tmp_path)
        cfg = config(root)
        path = outputs(root, "scores") / f"val_{cfg.training_sites[0]}_{cfg.model_hash}.parquet"
        pd.read_parquet(path).assign(split_fingerprint="STALE").to_parquet(path, index=False)
        with pytest.raises(AttributeError):  # inference is stubbed, so nothing refills it
            execute(NB06, root)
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
        execute(NB07, root)
        row = table(root, "acquisition_gaps").iloc[0]
        assert row["source_analysis_hash"] == pins["analysis"]
        assert row["analysis_hash"] == cfg.analysis_hash
        assert row["source_model_hash"] == pins["model"]
        assert row["model_hash"] == cfg.model_hash

        execute(NB08, root)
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
