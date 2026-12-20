from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pxr.config import ConfigError, _validate, compute_scoped_hash, load_config
from pxr.provenance import (
    ProvenanceError,
    atomic_write,
    clear_partial_run,
    compare_estimates,
    decision_flips,
    file_manifest,
    quarantine,
    refuse_overwrite,
    replace_derived,
    require_tested,
    verify_held_out_rows,
    verify_score_partition,
)
from pxr.stats.calibration import (
    CalibrationError,
    calibrate_fold,
    calibration_report,
    require_disjoint,
    select_threshold,
    threshold_sensitivity,
)
from pxr.stats.fairness import (
    StandardisedGap,
    hierarchical_reading,
    per_fold_gaps,
    two_proportion_test,
)
from pxr.stats.performance import (
    PerformanceError,
    bootstrap_auroc,
    confusion_counts,
    view_metrics,
)

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / "config" / "study_config.yaml"
LABEL = "Edema"


def decisions(n=1200, seed=0, *, folds=5):
    """Held-out-shaped frame with masked labels, a score and a decision per patient."""
    rng = np.random.default_rng(seed)
    view = np.where(rng.random(n) < 0.5, "AP", "PA")
    truth = (rng.random(n) < 0.4).astype(float)
    score = 1 / (1 + np.exp(-(rng.normal(0, 1, n) + 1.5 * truth - 0.4 * (view == "AP"))))
    truth[rng.random(n) < 0.3] = np.nan
    return pd.DataFrame({
        "patient_id": np.arange(n),
        "fold": np.arange(n) % folds,
        "view": view,
        f"{LABEL}_true": truth,
        f"{LABEL}_score": score,
        f"{LABEL}_predicted": (score >= 0.5).astype(float),
    })


def validation_and_test(n=2500, seed=1, folds=3):
    """Validation scored by each fold's model, on patients outside that fold."""
    test = decisions(n, seed, folds=folds).drop(columns=[f"{LABEL}_predicted"])
    frames = []
    for fold in range(folds):
        other = decisions(n, seed + fold + 10, folds=folds)
        other = other.drop(columns=[f"{LABEL}_predicted"])
        frames.append(pd.DataFrame({
            "patient_id": other["patient_id"].to_numpy() + n * (fold + 1),
            "fold": np.full(n, fold),
            "view": other["view"].to_numpy(),
            f"{LABEL}_true": other[f"{LABEL}_true"].to_numpy(),
            f"{LABEL}_score": other[f"{LABEL}_score"].to_numpy(),
        }))
    return pd.concat(frames, ignore_index=True), test


def gap_with(low, high, margin=0.02):
    return StandardisedGap(label=LABEL, site="s", stratum="view", gap_raw=0.1,
                           gap_standardised=0.1, delta=0.0, magnitude_ci_low=low,
                           magnitude_ci_high=high, equivalence_margin=margin)


class TestInterpretationFields:
    def test_a_small_real_shift_is_separated_from_a_large_one(self):
        small, large = gap_with(-0.015, -0.002), gap_with(-0.05, -0.03)
        assert small.verdict == large.verdict == "demographic_attenuation"
        assert small.magnitude_direction == large.magnitude_direction == "shrinks"
        assert small.within_margin and not large.within_margin

    def test_the_verdict_is_untouched_by_the_margin_flag(self):
        for margin in (0.01, 0.02, 0.05):
            assert replace(gap_with(0.002, 0.015), equivalence_margin=margin).verdict == (
                "demographic_masking")

    def test_covering_zero_inside_the_margin(self):
        gap = gap_with(-0.015, 0.015)
        assert gap.magnitude_direction == "no_detected_change"
        assert gap.within_margin and gap.verdict == "demographically_robust"

    def test_missing_intervals_claim_nothing(self):
        gap = gap_with(float("nan"), float("nan"))
        assert gap.magnitude_direction == "not estimated"
        assert not gap.within_margin

    def test_the_standardised_interval_reaches_the_row(self):
        gap = replace(gap_with(-0.01, 0.01), standardised_ci=(0.03, 0.07))
        row = gap.as_row()
        assert (row["std_ci_low"], row["std_ci_high"]) == (0.03, 0.07)
        assert {"magnitude_direction", "within_margin"} <= set(row)


class TestPerFoldGaps:
    def test_fold_counts_sum_to_the_pooled_test(self):
        frame = decisions()
        folds = per_fold_gaps(frame, [LABEL]).to_dict("records")
        pooled = two_proportion_test(frame, LABEL)
        assert len(folds) == 5
        assert sum(r["n_PA"] for r in folds) == pooled["n_a"]
        assert sum(r["n_AP"] for r in folds) == pooled["n_b"]
        missed = sum(r["missed_AP"] for r in folds) / pooled["n_b"]
        assert missed == pytest.approx(pooled["rate_b"])

    def test_a_fold_with_an_empty_arm_is_recorded_not_fatal(self):
        frame = decisions()
        keep = ~((frame["fold"].to_numpy() == 0) & (frame["view"].to_numpy() == "AP"))
        rows = per_fold_gaps(frame[keep], [LABEL]).to_dict("records")
        assert "no positive patients" in rows[0]["note"]
        assert rows[1]["note"] == ""


class TestConfusionArithmetic:
    def test_counts_by_hand(self):
        truth = np.array([1, 1, 0, 0, np.nan, 1])
        called = np.array([1, 0, 1, 0, 1, 1])
        assert confusion_counts(truth, called) == {
            "tp": 2, "fp": 1, "tn": 1, "fn": 1, "n_eligible": 5}

    def test_an_eligible_patient_without_a_decision_refuses(self):
        with pytest.raises(PerformanceError):
            confusion_counts(np.array([1.0]), np.array([np.nan]))

    def test_masked_patients_leave_every_denominator_but_prevalence_all(self):
        frame = decisions()
        rows = view_metrics(frame, [LABEL], replicates=0).to_dict("records")
        for row in rows:
            assert row["tp"] + row["fp"] + row["tn"] + row["fn"] == row["n_eligible"]
            assert row["n_eligible"] + row["n_masked"] == row["n_arm"]
            assert row["sensitivity"] + row["fnr"] == pytest.approx(1)
            assert row["specificity"] + row["fpr"] == pytest.approx(1)
            assert row["prevalence_all"] < row["prevalence_labelled"]
            assert row["population"] == "explicitly_labelled"

    def test_confusion_fnr_equals_the_primary_rate(self):
        frame = decisions()
        rows = {r["view"]: r for r in view_metrics(frame, [LABEL], replicates=0)
                .to_dict("records")}
        test = two_proportion_test(frame, LABEL)
        assert rows["PA"]["fnr"] == pytest.approx(test["rate_a"], abs=1e-12)
        assert rows["AP"]["fnr"] == pytest.approx(test["rate_b"], abs=1e-12)

    def test_fold_rows_aggregate_to_the_overall_counts(self):
        frame = decisions()
        overall = view_metrics(frame, [LABEL], replicates=0).to_dict("records")
        folded = view_metrics(frame, [LABEL], fold_col="fold", replicates=0).to_dict("records")
        for row in overall:
            for count in ("tp", "fp", "tn", "fn"):
                total = sum(r[count] for r in folded if r["view"] == row["view"])
                assert total == row[count]


class TestAuroc:
    def test_the_interval_brackets_the_estimate_and_repeats(self):
        frame = decisions()
        truth = frame[f"{LABEL}_true"].to_numpy(dtype=float)
        score = frame[f"{LABEL}_score"].to_numpy(dtype=float)
        first = bootstrap_auroc(truth, score, replicates=200, seed=3)
        assert first == bootstrap_auroc(truth, score, replicates=200, seed=3)
        row = view_metrics(frame, [LABEL], replicates=200).to_dict("records")[0]
        assert row["auroc_ci_low"] < row["auroc"] < row["auroc_ci_high"]

    def test_one_class_has_no_auroc(self):
        low, high, usable = bootstrap_auroc(np.ones(50), np.linspace(0, 1, 50))
        assert np.isnan(low) and np.isnan(high) and usable == 0


class TestThresholdSensitivity:
    def test_the_primary_target_reproduces_calibrate_and_apply(self):
        val, test = validation_and_test()
        _, by_target = threshold_sensitivity(val, test, [LABEL], [0.85, 0.90, 0.95])
        grid, alone = threshold_sensitivity(val, test, [LABEL], [0.90])
        assert np.array_equal(by_target[0.90][f"{LABEL}_predicted"].to_numpy(),
                              alone[0.90][f"{LABEL}_predicted"].to_numpy())
        for row in grid.to_dict("records"):
            fold = row["fold"]
            fitted = calibrate_fold(val[val["fold"].to_numpy() == fold], [LABEL], fold=fold)
            assert row["threshold"] == fitted.thresholds[LABEL]

    def test_thresholds_fall_as_the_target_rises(self):
        val, test = validation_and_test()
        grid, _ = threshold_sensitivity(val, test, [LABEL], [0.85, 0.90, 0.95])
        rows = grid.to_dict("records")
        for fold in range(3):
            cuts = [r["threshold"] for r in rows if r["fold"] == fold]
            assert cuts == sorted(cuts, reverse=True)

    def test_test_outcomes_cannot_move_a_threshold(self):
        val, test = validation_and_test()
        before, _ = threshold_sensitivity(val, test, [LABEL], [0.90])
        flipped = test.copy()
        flipped[f"{LABEL}_true"] = 1 - flipped[f"{LABEL}_true"].to_numpy()
        after, _ = threshold_sensitivity(val, flipped, [LABEL], [0.90])
        assert [r["threshold"] for r in before.to_dict("records")] == [
            r["threshold"] for r in after.to_dict("records")]

    def test_a_held_out_patient_in_validation_refuses(self):
        val, test = validation_and_test()
        leaked = pd.concat([val, test[test["fold"].to_numpy() == 0]], ignore_index=True)
        with pytest.raises(CalibrationError, match="both validation and held-out"):
            threshold_sensitivity(leaked, test, [LABEL], [0.90])

    def test_the_view_arm_records_its_pooled_temperature(self):
        val, test = validation_and_test()
        grid, _ = threshold_sensitivity(val, test, [LABEL], [0.90], arm="view")
        assert {"T_AP", "T_PA", "T_pooled"} <= set(grid.columns)
        assert {"view_fallback", "view_fallback_reason"} <= set(grid.columns)


class TestCalibrationByView:
    def test_the_report_carries_brier_and_slope_per_view(self):
        frame = decisions()
        frame[f"{LABEL}_calibrated"] = frame[f"{LABEL}_score"].to_numpy()
        row = calibration_report(frame, [LABEL]).to_dict("records")[0]
        for view in ("AP", "PA"):
            assert {f"ece_{view}", f"brier_{view}", f"slope_{view}",
                    f"intercept_{view}"} <= set(row)

    def test_the_report_carries_nll_per_view(self):
        from pxr.stats.calibration import negative_log_likelihood

        frame = decisions()
        frame[f"{LABEL}_calibrated"] = frame[f"{LABEL}_score"].to_numpy()
        row = calibration_report(frame, [LABEL]).to_dict("records")[0]
        for view in ("AP", "PA"):
            part = frame[frame.view == view]
            expected = negative_log_likelihood(part[f"{LABEL}_calibrated"].to_numpy(float),
                                               part[f"{LABEL}_true"].to_numpy(float))
            assert row[f"nll_{view}"] == pytest.approx(expected)
            assert row[f"n_labelled_{view}"] == part[f"{LABEL}_true"].notna().sum()
        assert row["by_view_scores"] == "calibrated"


class TestProvenanceGuards:
    def test_existing_files_are_refused_before_anything_is_written(self, tmp_path):
        original = tmp_path / "decisions.parquet"
        original.write_text("original")
        with pytest.raises(ProvenanceError, match="decisions.parquet"):
            refuse_overwrite([tmp_path / "new.csv", original])
        refuse_overwrite([tmp_path / "new.csv"])

    def test_the_manifest_records_absence_and_detects_change(self, tmp_path):
        target = tmp_path / "oof_a.parquet"
        target.write_text("one")
        first = file_manifest(tmp_path, ["oof_*.parquet", "val_*.parquet"]).to_dict("records")
        assert [r["status"] for r in first] == ["found", "not found"]
        target.write_text("two")
        second = file_manifest(tmp_path, ["oof_*.parquet"]).to_dict("records")
        assert second[0]["sha256"] != first[0]["sha256"]

    def test_comparison_flags_differences_only(self):
        old = pd.DataFrame([{"label": "A", "gap": 0.1, "verdict": "x", "extra": float("nan")}])
        new = pd.DataFrame([{"label": "A", "gap": 0.2, "verdict": "x", "extra": float("nan")}])
        rows = compare_estimates(old, new, ["label"], ["gap", "verdict", "extra"]).to_dict(
            "records")
        assert [r["match"] for r in rows] == [False, True, True]

    def test_a_row_on_one_side_only_is_a_mismatch(self):
        old = pd.DataFrame([{"label": "A", "gap": 0.1}])
        new = pd.DataFrame([{"label": "B", "gap": 0.1}])
        rows = compare_estimates(old, new, ["label"], ["gap"]).to_dict("records")
        assert not any(r["match"] for r in rows)


class TestPartialRuns:
    def outputs(self, tmp_path):
        return [tmp_path / "decisions.parquet", tmp_path / "calibration.csv"]

    def test_nothing_on_disk_is_a_clean_start(self, tmp_path):
        assert clear_partial_run(self.outputs(tmp_path), tmp_path / "q") == []

    def test_a_complete_set_is_refused_even_with_recovery_on(self, tmp_path):
        for path in self.outputs(tmp_path):
            path.write_text("original")
        with pytest.raises(ProvenanceError, match="refusing to overwrite"):
            clear_partial_run(self.outputs(tmp_path), tmp_path / "q", recover=True)

    def test_a_partial_set_needs_an_explicit_decision(self, tmp_path):
        first = self.outputs(tmp_path)[0]
        first.write_text("orphan")
        with pytest.raises(ProvenanceError, match="recover=True"):
            clear_partial_run(self.outputs(tmp_path), tmp_path / "q")
        assert first.exists()

    def test_recovery_moves_and_keeps_the_content(self, tmp_path):
        first = self.outputs(tmp_path)[0]
        first.write_text("orphan")
        moved = clear_partial_run(self.outputs(tmp_path), tmp_path / "q", recover=True)
        assert not first.exists()
        assert moved[0].read_text() == "orphan"

    def test_quarantining_twice_keeps_both_files(self, tmp_path):
        target = tmp_path / "val.parquet"
        target.write_text("one")
        first = quarantine(target, tmp_path / "q")
        target.write_text("two")
        second = quarantine(target, tmp_path / "q")
        assert first != second
        assert {first.read_text(), second.read_text()} == {"one", "two"}


class TestScorePartition:
    def frames(self):
        folds = pd.DataFrame({"patient_id": ["a", "b"], "fold": [0, 1]})
        val = pd.DataFrame({"patient_id": ["b", "a"], "fold": [0, 1],
                            "split_fingerprint": ["s", "s"],
                            "membership_fingerprint": ["m0", "m1"]})
        return folds.copy(), val, folds

    def check(self, oof, val, folds):
        verify_score_partition(oof, val, folds, split="s", membership={0: "m0", 1: "m1"})

    def test_matching_scores_pass(self):
        self.check(*self.frames())

    def test_a_missing_patient_refuses(self):
        oof, val, folds = self.frames()
        with pytest.raises(ProvenanceError, match="cover"):
            self.check(oof.iloc[:1], val, folds)

    def test_a_moved_patient_refuses(self):
        oof, val, folds = self.frames()
        with pytest.raises(ProvenanceError, match="carry a fold"):
            self.check(oof.assign(fold=[1, 0]), val, folds)

    def test_unstamped_validation_refuses(self):
        oof, val, folds = self.frames()
        with pytest.raises(ProvenanceError, match="lack"):
            self.check(oof, val.drop(columns="split_fingerprint"), folds)

    def test_a_membership_swapped_between_folds_refuses(self):
        oof, val, folds = self.frames()
        with pytest.raises(ProvenanceError, match="wrong membership"):
            self.check(oof, val.assign(membership_fingerprint=["m1", "m0"]), folds)


    def test_a_patient_twice_in_one_folds_validation_refuses(self):
        oof, val, folds = self.frames()
        doubled = pd.concat([val, val.iloc[:1]], ignore_index=True)
        with pytest.raises(ProvenanceError, match="twice in one fold"):
            self.check(oof, doubled, folds)

    def test_a_patient_in_two_models_validation_is_legitimate(self):
        oof, val, folds = self.frames()
        reused = val.assign(patient_id=["c", "c"])
        self.check(oof, reused, folds)


class TestHeldOutRows:
    folds = pd.DataFrame({"patient_id": ["a", "b"], "fold": [0, 1]})

    def test_the_recorded_partition_passes_in_any_order(self):
        verify_held_out_rows(self.folds.iloc[::-1], self.folds)

    def test_a_repeat_with_the_right_fold_refuses(self):
        doubled = pd.concat([self.folds, self.folds.iloc[:1]], ignore_index=True)
        with pytest.raises(ProvenanceError, match="more than once"):
            verify_held_out_rows(doubled, self.folds)

    def test_a_repeated_fold_table_refuses(self):
        doubled = pd.concat([self.folds, self.folds.iloc[:1]], ignore_index=True)
        with pytest.raises(ProvenanceError, match="fold table"):
            verify_held_out_rows(self.folds, doubled)

    def test_a_missing_or_extra_patient_refuses(self):
        extra = pd.DataFrame({"patient_id": ["a", "z"], "fold": [0, 1]})
        with pytest.raises(ProvenanceError, match="do not cover"):
            verify_held_out_rows(extra, self.folds)

    def test_a_missing_fold_refuses(self):
        blank = self.folds.assign(fold=[0, float("nan")])
        with pytest.raises(ProvenanceError, match="carry a fold"):
            verify_held_out_rows(blank, self.folds)


class TestScoresMustBeProbabilities:
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 1.7, -0.1])
    def test_held_out_scores_refuse(self, value):
        val, test = validation_and_test()
        test[f"{LABEL}_score"] = test[f"{LABEL}_score"].to_numpy().copy()
        test.loc[test.index[0], f"{LABEL}_score"] = value
        with pytest.raises(CalibrationError, match="not probabilities"):
            threshold_sensitivity(val, test, [LABEL], [0.90])

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.7])
    def test_validation_scores_refuse_even_past_the_fallback(self, value):
        val, _ = validation_and_test()
        val.loc[val.index[0], f"{LABEL}_score"] = value
        block = val[val["fold"].to_numpy() == 0]
        with pytest.raises(CalibrationError, match="not probabilities"):
            calibrate_fold(block, [LABEL], fold=0, uncalibratable="identity")

    def test_a_nan_positive_cannot_flatter_achieved_sensitivity(self):
        scores = np.r_[float("nan"), np.linspace(0.1, 0.9, 9)]
        with pytest.raises(CalibrationError, match="not probabilities"):
            select_threshold(scores, np.ones(10))

    def test_a_masked_patient_with_no_score_does_not_block_selection(self):
        scores = np.array([float("nan"), 0.2, 0.8])
        threshold, _ = select_threshold(scores, np.array([float("nan"), 1.0, 1.0]),
                                        target_sensitivity=0.5)
        assert threshold == 0.8

    def test_the_boundaries_of_a_probability_are_allowed(self):
        threshold, _ = select_threshold(np.array([0.0, 1.0]), np.array([1.0, 1.0]),
                                        target_sensitivity=0.5)
        assert threshold == 1.0


class TestRequireDisjoint:
    def test_shared_patients_refuse(self):
        one = pd.DataFrame({"patient_id": ["a", "b"]})
        with pytest.raises(CalibrationError, match="both validation and held-out"):
            require_disjoint(one, one.iloc[:1], 3)

    def test_separate_patients_pass(self):
        require_disjoint(pd.DataFrame({"patient_id": ["a"]}),
                         pd.DataFrame({"patient_id": ["b"]}), 3)


class TestDecisionFlips:
    def test_row_order_is_not_a_flip(self):
        saved = pd.DataFrame({"patient_id": [1, 2], f"{LABEL}_predicted": [0.0, 1.0]})
        rows = decision_flips(saved, saved.iloc[::-1], [LABEL]).to_dict("records")
        assert rows == [{"label": LABEL, "n": 2, "flips": 0}]

    def test_flips_are_counted_per_label(self):
        saved = pd.DataFrame({"patient_id": [1, 2], f"{LABEL}_predicted": [0.0, 1.0]})
        rebuilt = saved.assign(**{f"{LABEL}_predicted": [1.0, 1.0]})
        assert decision_flips(saved, rebuilt, [LABEL])["flips"].sum() == 1

    def test_different_patients_refuse(self):
        saved = pd.DataFrame({"patient_id": [1], f"{LABEL}_predicted": [0.0]})
        with pytest.raises(ProvenanceError, match="same patients"):
            decision_flips(saved, saved.assign(patient_id=[2]), [LABEL])


class TestRequireTested:
    gaps = pd.DataFrame({"label": ["A", "B"], "p_value": [0.01, float("nan")]})

    def test_tested_labels_pass(self):
        require_tested(self.gaps, ["A"])

    def test_an_absent_label_refuses(self):
        with pytest.raises(ProvenanceError, match="C"):
            require_tested(self.gaps, ["A", "C"])

    def test_a_label_with_a_missing_p_value_refuses(self):
        with pytest.raises(ProvenanceError, match="B"):
            require_tested(self.gaps, ["B"])


class TestHierarchicalReading:
    def read(self, **changes):
        row = {"reject": True, "raw_ci_low": 0.03, "raw_ci_high": 0.09, "gap_raw": 0.06,
               "positivity_ok": True, "verdict": "demographically_robust", **changes}
        return hierarchical_reading(pd.DataFrame([row]), meaningful=0.05).to_dict("records")[0]

    def test_a_full_disparity_shows_the_verdict(self):
        row = self.read()
        assert row["disparity_detected"] and row["reading"] == "demographically_robust"

    @pytest.mark.parametrize("changes", [
        {"reject": False},
        {"raw_ci_low": -0.01},
        {"gap_raw": 0.04, "raw_ci_low": 0.01},
    ])
    def test_each_condition_is_required(self, changes):
        row = self.read(**changes)
        assert not row["disparity_detected"]
        assert row["reading"] == "no disparity to interpret"

    def test_a_negative_gap_counts_by_magnitude(self):
        assert self.read(gap_raw=-0.06, raw_ci_low=-0.09, raw_ci_high=-0.03)["disparity_detected"]

    def test_unsupported_positivity_withholds_the_verdict(self):
        assert self.read(positivity_ok=False)["reading"] == (
            "disparity detected; standardisation unsupported")


class TestPosthocConfig:
    def test_the_posthoc_block_moves_no_scoped_hash(self):
        cfg = load_config(CONFIG)
        without = {k: v for k, v in cfg.data.items() if k != "posthoc"}
        without["paths"] = {k: v for k, v in cfg.data["paths"].items() if k != "posthoc"}
        for scope in ("cohort", "split", "model", "analysis"):
            assert compute_scoped_hash(cfg.data, scope) == compute_scoped_hash(without, scope)

    def test_an_unpinned_source_hash_is_the_current_hash(self):
        cfg = load_config(CONFIG)
        assert cfg.source_hash("model") == cfg.model_hash

    def test_a_pinned_source_hash_wins_without_moving_the_current_one(self):
        cfg = load_config(CONFIG)
        current = cfg.model_hash
        cfg.data["posthoc"]["source_hashes"]["model"] = "1a0dd201974f"
        assert cfg.source_hash("model") == "1a0dd201974f"
        assert cfg.model_hash == current

    def test_the_grid_must_contain_the_primary_target(self):
        cfg = load_config(CONFIG)
        cfg.data["posthoc"]["sensitivity_targets"] = [0.85, 0.95]
        with pytest.raises(ConfigError, match="primary"):
            _validate(cfg.data)


_MAGIC = re.compile(r"^(\s*)[!%][a-z].*$")


def _code(path: Path) -> list[str]:
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def _module(path: Path) -> ast.Module:
    lines = [_MAGIC.sub(r"\1pass", line) for cell in _code(path)
             for line in cell.splitlines()]
    return ast.parse("\n".join(lines))


def _rebound_paths(tree: ast.Module) -> list[str]:
    """Names first bound to a path and later rebound to something else."""
    paths, offenders = set(), []

    def is_path(node) -> bool:
        if isinstance(node, ast.Call):
            return (getattr(node.func, "id", "") == "Path"
                    or getattr(node.func, "attr", "") == "require_root")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return is_path(node.left) or getattr(node.left, "id", "") in paths
        return False

    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if is_path(node.value):
                paths.add(name)
            elif name in paths:
                offenders.append(name)
    return offenders


class TestNotebooks:
    def test_no_notebook_rebinds_a_path_variable(self):
        offenders = {path.name: _rebound_paths(_module(path))
                     for path in sorted((REPO / "notebooks").glob("*.ipynb"))}
        assert not any(offenders.values()), offenders

    def test_the_guard_catches_the_notebook_06_defect(self):
        tree = ast.parse("ROOT = Path('r')\nCALIB = ROOT / 'x'\n"
                         "CALIB = cfg.analysis['calibration']\n")
        assert _rebound_paths(tree) == ["CALIB"]

    def test_the_guard_sees_the_root_the_notebooks_actually_use(self):
        tree = ast.parse("ROOT = cfg.require_root()\nCALIB = ROOT / 'x'\n"
                         "CALIB = cfg.analysis['calibration']\n")
        assert _rebound_paths(tree) == ["CALIB"]

    def test_the_guard_catches_the_defect_in_notebook_06_itself(self):
        path = REPO / "notebooks" / "06_calibrate_and_threshold.ipynb"
        source = ast.unparse(_module(path))
        assert "CAL_CFG = cfg.analysis['calibration']" in source
        assert "CALIB" in _rebound_paths(ast.parse(source.replace("CAL_CFG", "CALIB")))

    def test_notebook_07_exports_the_standardised_interval(self):
        source = "\n".join(_code(REPO / "notebooks" / "07_primary_analysis.ipynb"))
        assert "'std_ci_low', 'std_ci_high'" in source
        assert "'within_margin'" in source

    def test_posthoc_notebooks_write_outside_the_original_directories(self):
        source = "\n".join(_code(REPO / "notebooks" / "07_primary_analysis.ipynb"))
        assert "out.to_csv(POSTHOC / name" in source
        assert "ANALYSIS / name" not in source
        posthoc = "\n".join(_code(REPO / "notebooks" / "08_posthoc_analyses.ipynb"))
        for call in ast.walk(_module(REPO / "notebooks" / "08_posthoc_analyses.ipynb")):
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr in ("to_csv", "to_parquet")):
                assert ast.unparse(call.args[0]).startswith("POSTHOC"), ast.unparse(call)
        assert "post hoc" in posthoc

    def test_notebook_06_refuses_to_replace_saved_outputs(self):
        source = "\n".join(_code(REPO / "notebooks" / "06_calibrate_and_threshold.ipynb"))
        assert "clear_partial_run(" in source
        assert "require_disjoint(" in source
        assert ".unlink(" not in source


class TestReplacingDerivedOutputs:
    @staticmethod
    def write(text):
        return lambda path: path.write_text(text)

    @pytest.fixture
    def saved(self, tmp_path):
        paths = [tmp_path / "decisions_s_a_h.parquet", tmp_path / "calibration_s_a_h.csv"]
        for path in paths:
            path.write_text("old")
        return paths

    def test_old_versions_are_archived_and_logged(self, tmp_path, saved):
        archive = replace_derived({path: self.write("new") for path in saved},
                                  tmp_path / "replaced", reason="outdated")
        assert all(path.read_text() == "new" for path in saved)
        assert all((archive / path.name).read_text() == "old" for path in saved)
        log = pd.read_csv(archive / "replacement_log.csv")
        assert set(log["file"]) == {path.name for path in saved}
        assert set(log["reason"]) == {"outdated"}
        assert (log["previous_sha256"] != log["new_sha256"]).all()

    @pytest.mark.parametrize("name", [
        "shard_0000.npy", "index.parquet", "manifest.json", "cohort_mimic-cxr_h.parquet",
        "folds_h.parquet", "fingerprints_h.csv", "mimic-cxr_fold0.pt",
        "oof_mimic-cxr_h.parquet", "val_mimic-cxr_h.parquet",
    ])
    def test_anything_unapproved_is_refused(self, tmp_path, saved, name):
        protected = tmp_path / name
        protected.write_text("original")
        with pytest.raises(ProvenanceError, match="not an approved derived output"):
            replace_derived({saved[0]: self.write("new"), protected: self.write("new")},
                            tmp_path / "replaced", reason="x")
        assert protected.read_text() == "original" and saved[0].read_text() == "old"
        assert not (tmp_path / "replaced").exists()

    def test_a_write_that_dies_changes_nothing(self, tmp_path, saved):
        def dies(path):
            path.write_text("half")
            raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            replace_derived({saved[0]: self.write("new"), saved[1]: dies},
                            tmp_path / "replaced", reason="x")
        assert all(path.read_text() == "old" for path in saved)
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in saved)

    def test_a_failure_between_replacements_loses_nothing(self, tmp_path, saved, monkeypatch):
        real, calls = os.replace, []

        def fails_second(source, target):
            calls.append(target)
            if len(calls) == 2:
                raise OSError("connection lost")
            real(source, target)

        monkeypatch.setattr("pxr.provenance.os.replace", fails_second)
        with pytest.raises(OSError, match="connection lost"):
            replace_derived({path: self.write("new") for path in saved},
                            tmp_path / "replaced", reason="x")
        (archive,) = (tmp_path / "replaced").iterdir()
        assert all((archive / path.name).read_text() == "old" for path in saved)
        assert (archive / "replacement_log.csv").exists()


class TestAtomicWrite:
    def test_a_finished_write_leaves_only_the_file(self, tmp_path):
        target = tmp_path / "out.csv"
        atomic_write(target, lambda path: path.write_text("whole"))
        assert target.read_text() == "whole"
        assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]

    def test_an_interrupted_write_leaves_no_target(self, tmp_path):
        target = tmp_path / "out.csv"

        def dies(path):
            path.write_text("half")
            raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            atomic_write(target, dies)
        assert list(tmp_path.iterdir()) == []


class TestReproducibilityManifest:
    def _inputs(self, tmp_path):
        (tmp_path / "a.csv").write_text("x\n1\n")
        return file_manifest(tmp_path, ["a.csv"])

    def _manifest(self, tmp_path, **overrides):
        from pxr.provenance import reproducibility_manifest, run_environment

        kwargs = dict(
            hashes={"analysis": "abc"}, source_hashes={"analysis": "abc"},
            supplementary_settings={"sensitivity_targets": [0.85, 0.9, 0.95]},
            seeds={"bootstrap": 42}, statistical_parameters={"alpha": 0.05},
            inputs=self._inputs(tmp_path), outputs=self._inputs(tmp_path),
            output_status={"a.csv": "implemented, not executed on study data"},
            environment=run_environment(packages=()), repo=tmp_path,
        )
        kwargs.update(overrides)
        return reproducibility_manifest(**kwargs)

    def test_is_json_serialisable_and_carries_digests(self, tmp_path):
        manifest = self._manifest(tmp_path)
        text = json.dumps(manifest)
        assert manifest["inputs"][0]["sha256"] == file_manifest(tmp_path, ["a.csv"]).sha256[0]
        assert "python" in manifest["environment"] and json.loads(text)["seeds"]["bootstrap"]

    def test_a_missing_input_is_refused(self, tmp_path):
        with pytest.raises(ProvenanceError, match="not found"):
            self._manifest(tmp_path, inputs=file_manifest(tmp_path, ["absent.csv"]))

    def test_no_repository_is_recorded_not_raised(self, tmp_path):
        assert self._manifest(tmp_path)["repository"]["commit"] == "unavailable"

    def test_this_repository_reports_a_commit(self):
        from pxr.provenance import git_commit

        commit = git_commit(Path(__file__).resolve().parents[1])["commit"]
        assert commit == "unavailable" or re.fullmatch(r"[0-9a-f]{40}", commit)

    def test_supplementary_fingerprint_tracks_its_settings(self, tmp_path):
        from pxr.provenance import settings_fingerprint

        a = self._manifest(tmp_path)["supplementary_settings_fingerprint"]
        b = self._manifest(tmp_path, supplementary_settings={"sensitivity_targets": [0.9]})
        assert a != b["supplementary_settings_fingerprint"]
        assert settings_fingerprint({"x": 1, "y": 2}) == settings_fingerprint({"y": 2, "x": 1})

    def test_posthoc_settings_leave_the_analysis_hash_alone(self):
        data = load_config(Path(__file__).resolve().parents[1]
                           / "config" / "study_config.yaml").data
        before = compute_scoped_hash(data, "analysis")
        changed = {**data, "posthoc": {**data.get("posthoc", {}), "new": 1}}
        assert compute_scoped_hash(changed, "analysis") == before
