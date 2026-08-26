from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pxr.data.splits import (
    DEFAULT_MIN_VAL_STRATUM,
    EXTERNAL_FOLD,
    SplitError,
    SplitFingerprintError,
    assemble_out_of_fold,
    assign_folds,
    cell_balance_report,
    fold_balance_report,
    fold_membership,
    membership_fingerprint,
    plan_validation_allocation,
    split_fingerprint,
    validate_folds,
)

STRATA = ["view", "sex", "Cardiomegaly"]


def make_cohort(site="mimic-cxr", n=2000, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 95, n).astype(float)
    return pd.DataFrame({
        "patient_id": [f"{site}-{i}" for i in range(n)],
        "site": site,
        "view": rng.choice(["AP", "PA"], n, p=[0.42, 0.58]),
        "sex": rng.choice(["Female", "Male"], n),
        "age": age,
        "age_bin": pd.cut(age, [18, 40, 60, 80, 121],
                          labels=["18-39", "40-59", "60-79", "80+"],
                          right=False).astype(str),
        "Cardiomegaly": rng.binomial(1, 0.13, n).astype(float),
        "Atelectasis": rng.binomial(1, 0.13, n).astype(float),
    })


def folded(**kw):
    return assign_folds(make_cohort(**kw), is_training_site=True, stratify_by=STRATA)


class TestAssignment:
    def test_every_patient_gets_exactly_one_fold(self):
        out = folded()
        assert out["fold"].notna().all()
        assert out.groupby("patient_id")["fold"].nunique().max() == 1

    def test_folds_are_near_equal_in_size(self):
        sizes = folded(n=5000)["fold"].value_counts()
        assert (sizes.max() - sizes.min()) / sizes.mean() < 0.02

    def test_assignment_is_deterministic(self):
        a = assign_folds(make_cohort(), is_training_site=True, stratify_by=STRATA, seed=7)
        b = assign_folds(make_cohort(), is_training_site=True, stratify_by=STRATA, seed=7)
        pd.testing.assert_series_equal(a["fold"], b["fold"])

    def test_remainder_patients_are_not_biased_to_low_folds(self):
        """Dealing always from fold 0 would skew composition while sizes still looked even."""
        counts = np.zeros(5)
        for seed in range(40):
            cohort = make_cohort(n=137, seed=seed)      # Choose a size indivisible by 5.
            out = assign_folds(cohort, is_training_site=True, stratify_by=STRATA, seed=seed)
            sizes = out["fold"].value_counts().reindex(range(5), fill_value=0).to_numpy()
            counts += sizes == sizes.max()               # Record which folds took the remainder.
        share = counts / counts.sum()
        assert share.max() - share.min() < 0.20, f"remainder skew: {share}"

    def test_non_training_site_is_wholly_external(self):
        out = assign_folds(make_cohort("site-c"), is_training_site=False, stratify_by=STRATA)
        assert set(out["fold"]) == {EXTERNAL_FOLD}

    def test_stratified_variables_stay_even(self):
        cohort = make_cohort(n=10000)
        out = assign_folds(cohort, is_training_site=True, stratify_by=STRATA)
        for col, value in [("view", "AP"), ("sex", "Female"), ("Cardiomegaly", 1)]:
            overall = (cohort[col] == value).mean()
            for _, block in out.groupby("fold"):
                assert abs((block[col] == value).mean() - overall) < 0.02

    def test_prevalence_is_never_engineered(self):
        cohort = make_cohort(n=5000)
        out = assign_folds(cohort, is_training_site=True, stratify_by=STRATA)
        assert (out["Cardiomegaly"] == 1).mean() == (cohort["Cardiomegaly"] == 1).mean()
        assert len(out) == len(cohort)


class TestNestedMembership:
    def test_development_set_is_eighty_percent(self):
        cohort = folded(n=5000)
        role = fold_membership(0, cohort, stratify_by=STRATA)
        assert abs((role != "test").mean() - 0.80) < 0.02

    def test_training_share_exceeds_a_whole_validation_fold(self):
        """Spending a fold on validation would leave 60%; nesting leaves ~68%."""
        cohort = folded(n=5000)
        role = fold_membership(0, cohort, stratify_by=STRATA, val_fraction=0.15)
        assert 0.64 < (role == "train").mean() < 0.72

    def test_validation_never_touches_the_test_fold(self):
        """Otherwise the operating threshold is tuned on the patients it is judged against."""
        cohort = folded(n=4000)
        for k in range(5):
            role = fold_membership(k, cohort, stratify_by=STRATA)
            val_folds = set(cohort.loc[role == "val", "fold"])
            assert k not in val_folds

    def test_roles_partition_the_cohort(self):
        cohort = folded(n=3000)
        role = fold_membership(2, cohort, stratify_by=STRATA)
        assert set(role) == {"train", "val", "test"}
        assert len(role) == len(cohort)

    def test_every_fold_tests_once_across_the_loop(self):
        cohort = folded(n=3000)
        tested = pd.Series(0, index=cohort.index)
        for k in range(5):
            tested += (fold_membership(k, cohort, stratify_by=STRATA) == "test").astype(int)
        assert (tested == 1).all()

    def test_validation_is_deterministic(self):
        cohort = folded(n=2000)
        a = fold_membership(1, cohort, stratify_by=STRATA, seed=5)
        b = fold_membership(1, cohort, stratify_by=STRATA, seed=5)
        pd.testing.assert_series_equal(a, b)

    def test_validation_share_is_configurable(self):
        cohort = folded(n=5000)
        small = fold_membership(0, cohort, stratify_by=STRATA, val_fraction=0.10)
        large = fold_membership(0, cohort, stratify_by=STRATA, val_fraction=0.30)
        assert (large == "val").sum() > (small == "val").sum()

    def test_out_of_range_fold_raises(self):
        with pytest.raises(SplitError, match="outside range"):
            fold_membership(9, folded(), stratify_by=STRATA)

    def test_unassigned_cohort_raises(self):
        with pytest.raises(SplitError, match="assign_folds first"):
            fold_membership(0, make_cohort(), stratify_by=STRATA)

    def test_invalid_val_fraction_raises(self):
        with pytest.raises(SplitError, match="val_fraction"):
            fold_membership(0, folded(), stratify_by=STRATA, val_fraction=1.5)


class TestGuards:
    def test_empty_cohort_rejected(self):
        with pytest.raises(SplitError, match="empty"):
            assign_folds(make_cohort().iloc[0:0], is_training_site=True, stratify_by=STRATA)

    def test_duplicate_patients_rejected(self):
        cohort = pd.concat([make_cohort(n=20)] * 2, ignore_index=True)
        with pytest.raises(SplitError, match="not unique"):
            assign_folds(cohort, is_training_site=True, stratify_by=STRATA)

    def test_empty_stratification_rejected(self):
        """Which variables are balanced is a pre-specified choice, not a default."""
        with pytest.raises(SplitError, match="pre-specified"):
            assign_folds(make_cohort(), is_training_site=True, stratify_by=[])

    def test_missing_stratify_column_rejected(self):
        with pytest.raises(SplitError, match="absent column"):
            assign_folds(make_cohort(), is_training_site=True, stratify_by=["race"])

    def test_single_fold_rejected(self):
        with pytest.raises(SplitError, match="at least 2"):
            assign_folds(make_cohort(), is_training_site=True, stratify_by=STRATA, n_folds=1)


class TestValidation:
    def _folds(self):
        return {
            "mimic-cxr": folded(site="mimic-cxr"),
            "site-b": folded(site="site-b", seed=1),
            "site-c": assign_folds(make_cohort("site-c"), is_training_site=False,
                                stratify_by=STRATA),
        }

    def test_valid_folds_pass(self):
        report = validate_folds(self._folds(), training_sites=["mimic-cxr", "site-b"])
        assert report.ok.all(), report.to_string(index=False)

    def test_patient_in_two_folds_raises(self):
        folds = self._folds()
        leaked = folds["mimic-cxr"].copy()
        dup = leaked.iloc[[0]].copy()
        dup["fold"] = (dup["fold"] + 1) % 5
        folds["mimic-cxr"] = pd.concat([leaked, dup], ignore_index=True)
        with pytest.raises(SplitError, match="more than one fold"):
            validate_folds(folds, training_sites=["mimic-cxr", "site-b"])

    def test_external_site_with_a_real_fold_is_flagged(self):
        folds = self._folds()
        folds["site-c"].loc[0, "fold"] = 2
        report = validate_folds(folds, training_sites=["mimic-cxr", "site-b"])
        row = report[(report.site == "site-c") & (report.check == "fold_membership")].iloc[0]
        assert not row.ok and "wholly external" in row.note


class TestBalanceReports:
    def test_fold_report_marks_controlled_variables(self):
        report = fold_balance_report(folded(n=6000), ["Cardiomegaly", "Atelectasis"],
                                     stratify_by=STRATA)
        assert len(report) == 5
        assert "Cardiomegaly*" in report.columns    # Expect a star on labels stratified upon.
        assert "Atelectasis" in report.columns       # Expect no star on labels only verified.
        assert any(c.startswith("age ") for c in report.columns)

    def test_uncontrolled_label_stays_close_across_folds(self):
        report = fold_balance_report(folded(n=20000), ["Atelectasis"], stratify_by=STRATA)
        assert report["Atelectasis"].max() - report["Atelectasis"].min() < 0.02

    def test_cell_report_counts_positives_per_fold(self):
        """Fold sizes say little; positives per demographic x view cell say everything."""
        report = cell_balance_report(folded(n=8000), ["Cardiomegaly"], strata=("sex",))
        assert {"label", "view", "stratum", "level", "min", "max", "spread"} <= set(report.columns)
        assert (report["min"] > 0).all()

    def test_cell_report_sorts_thinnest_first(self):
        report = cell_balance_report(folded(n=8000), ["Cardiomegaly", "Atelectasis"])
        assert report["min"].is_monotonic_increasing

    def test_cell_report_requires_a_view_column(self):
        with pytest.raises(SplitError, match="view"):
            cell_balance_report(folded().drop(columns=["view"]), ["Cardiomegaly"])


class TestLeakageGuarantees:
    """The three properties the whole out-of-fold design rests on.

    Each is stated directly rather than inferred from summary statistics, because a
    violation of any one would invalidate every downstream number while leaving the
    fold sizes looking perfectly reasonable.
    """

    def test_train_val_test_are_mutually_exclusive(self):
        cohort = folded(n=4000)
        for k in range(5):
            role = fold_membership(k, cohort, stratify_by=STRATA)
            train = set(cohort.loc[role == "train", "patient_id"])
            val = set(cohort.loc[role == "val", "patient_id"])
            test = set(cohort.loc[role == "test", "patient_id"])
            assert not train & val, f"fold {k}: patient in train and val"
            assert not train & test, f"fold {k}: patient in train and test"
            assert not val & test, f"fold {k}: patient in val and test"
            assert len(train | val | test) == len(cohort), f"fold {k}: patient unassigned"

    def test_every_patient_belongs_to_exactly_one_outer_fold(self):
        cohort = folded(n=4000)
        per_patient = cohort.groupby("patient_id")["fold"].nunique()
        assert (per_patient == 1).all()
        assert len(per_patient) == len(cohort)

    def test_every_patient_is_a_test_patient_exactly_once(self):
        """This is what makes the pooled table a genuine out-of-fold prediction set."""
        cohort = folded(n=4000)
        times_tested = pd.Series(0, index=cohort.index)
        for k in range(5):
            times_tested += (fold_membership(k, cohort, stratify_by=STRATA) == "test").astype(int)
        assert (times_tested == 1).all(), (
            f"{int((times_tested != 1).sum())} patient(s) tested a number of times other than one"
        )

    def test_no_patient_ever_trains_on_the_fold_that_tests_them(self):
        cohort = folded(n=3000)
        for k in range(5):
            role = fold_membership(k, cohort, stratify_by=STRATA)
            tested_here = cohort.loc[role == "test", "patient_id"]
            trained_here = set(cohort.loc[role.isin(["train", "val"]), "patient_id"])
            assert not set(tested_here) & trained_here


class TestValidationAllocation:
    """Small strata are handled by an explicit rule, not by rounding."""

    def test_tiny_strata_are_skipped_explicitly(self):
        development = pd.DataFrame({
            "view": ["AP"] * 3 + ["PA"] * 100,
            "sex": ["Female"] * 103,
        })
        plan = plan_validation_allocation(
            development, stratify_by=["view", "sex"], val_fraction=0.15
        )
        tiny = plan[plan["n_patients"] == 3].iloc[0]
        assert tiny["skipped"] and tiny["n_val"] == 0

    def test_skipping_is_visible_in_the_plan(self):
        """A silent skip is the failure mode; the plan must record it."""
        development = pd.DataFrame({"view": ["AP"] * 2 + ["PA"] * 50,
                                    "sex": ["Male"] * 52})
        plan = plan_validation_allocation(
            development, stratify_by=["view", "sex"], val_fraction=0.15
        )
        assert plan["skipped"].any()
        assert {"stratum", "n_patients", "exact", "n_val", "skipped"} <= set(plan.columns)

    def test_total_matches_the_target_rather_than_drifting_low(self):
        """Independent rounding down in each stratum would lose validation patients."""
        cohort = folded(n=5000)
        development = cohort[cohort["fold"] != 0]
        plan = plan_validation_allocation(
            development, stratify_by=STRATA, val_fraction=0.15
        )
        target = round(len(development) * 0.15)
        assert abs(int(plan["n_val"].sum()) - target) <= 1

    def test_min_stratum_size_is_configurable(self):
        development = pd.DataFrame({"view": ["AP"] * 8 + ["PA"] * 80,
                                    "sex": ["Female"] * 88})
        strict = plan_validation_allocation(
            development, stratify_by=["view", "sex"], val_fraction=0.15,
            min_stratum_size=20,
        )
        lax = plan_validation_allocation(
            development, stratify_by=["view", "sex"], val_fraction=0.15,
            min_stratum_size=5,
        )
        assert strict["skipped"].sum() > lax["skipped"].sum()

    def test_default_threshold_is_stated_not_implicit(self):
        assert DEFAULT_MIN_VAL_STRATUM >= 2


class TestOutOfFoldAssembly:
    """The pooled table is what every downstream number is computed from."""

    def _setup(self, n=1000):
        cohort = folded(n=n)
        preds = {
            k: pd.DataFrame({
                "patient_id": cohort.loc[cohort.fold == k, "patient_id"].values,
                "score": 0.5,
            })
            for k in range(5)
        }
        return cohort, preds, split_fingerprint(cohort)

    def test_pooled_table_covers_every_patient_exactly_once(self):
        cohort, preds, fp = self._setup()
        pooled = assemble_out_of_fold(preds, cohort, expected_fingerprint=fp)
        assert len(pooled) == len(cohort)
        assert not pooled["patient_id"].duplicated().any()
        assert set(pooled["patient_id"]) == set(cohort["patient_id"])

    def test_each_prediction_records_its_fold(self):
        cohort, preds, fp = self._setup()
        pooled = assemble_out_of_fold(preds, cohort, expected_fingerprint=fp)
        assigned = cohort.set_index("patient_id")["fold"]
        assert (pooled["patient_id"].map(assigned) == pooled["fold"]).all()

    def test_duplicate_prediction_raises(self):
        cohort, preds, fp = self._setup()
        preds[1] = pd.concat([preds[1], preds[0].iloc[[0]]], ignore_index=True)
        with pytest.raises(SplitError, match="more than once"):
            assemble_out_of_fold(preds, cohort, expected_fingerprint=fp)

    def test_missing_patient_raises(self):
        """A silently excluded patient would bias every estimate that follows."""
        cohort, preds, fp = self._setup()
        preds[2] = preds[2].iloc[1:]
        with pytest.raises(SplitError, match="no prediction"):
            assemble_out_of_fold(preds, cohort, expected_fingerprint=fp)

    def test_prediction_from_the_wrong_fold_raises(self):
        cohort, preds, fp = self._setup()
        swapped = preds[0].copy()
        preds[0] = preds[1].copy()
        preds[1] = swapped
        with pytest.raises(SplitError, match="did not hold that patient out"):
            assemble_out_of_fold(preds, cohort, expected_fingerprint=fp)

    def test_missing_fold_raises(self):
        cohort, preds, fp = self._setup()
        del preds[3]
        with pytest.raises(SplitError, match="no predictions for fold"):
            assemble_out_of_fold(preds, cohort, expected_fingerprint=fp)


class TestAllocationIsEnforced:
    """A shortfall must fail loudly; silence is the failure mode being removed."""

    def test_many_ineligible_strata_still_reach_the_target(self):
        """Ineligible strata contribute nothing, so eligible ones must absorb the rest."""
        development = pd.DataFrame({"g": list(np.repeat(np.arange(4), 2000))
                                        + list(np.repeat(np.arange(100, 300), 4))})
        plan = plan_validation_allocation(development, stratify_by=["g"],
                                          val_fraction=0.15, min_stratum_size=7)
        assert int(plan["n_val"].sum()) == round(len(development) * 0.15)
        assert plan["skipped"].sum() == 200      # Confirm the tiny strata were excluded.

    def test_impossible_allocation_raises_rather_than_returning_short(self):
        """400 strata of five: nothing is eligible, so the target cannot be met."""
        development = pd.DataFrame({"g": np.repeat(np.arange(400), 5)})
        with pytest.raises(SplitError, match="validation patients are required"):
            plan_validation_allocation(development, stratify_by=["g"],
                                       val_fraction=0.15, min_stratum_size=7)

    def test_error_names_the_remedies(self):
        development = pd.DataFrame({"g": np.repeat(np.arange(400), 5)})
        with pytest.raises(SplitError, match="Coarsen stratify_by or lower"):
            plan_validation_allocation(development, stratify_by=["g"],
                                       val_fraction=0.15, min_stratum_size=7)

    def test_no_stratum_is_allocated_beyond_its_size(self):
        development = pd.DataFrame({"g": list(np.repeat([0], 500))
                                        + list(np.repeat(np.arange(50, 150), 5))})
        plan = plan_validation_allocation(development, stratify_by=["g"],
                                          val_fraction=0.15, min_stratum_size=7)
        assert (plan["n_val"] <= plan["n_patients"]).all()

    def test_target_is_exact_across_a_range_of_fractions(self):
        cohort = folded(n=5000)
        development = cohort[cohort["fold"] != 0]
        for fraction in (0.05, 0.10, 0.15, 0.25):
            plan = plan_validation_allocation(development, stratify_by=["view", "sex"],
                                              val_fraction=fraction, min_stratum_size=7)
            assert int(plan["n_val"].sum()) == round(len(development) * fraction)


class TestValidationStratification:
    """Validation is stratified more coarsely than the outer folds, on purpose."""

    def test_defaults_to_dropping_pathology_terms(self):
        cohort = folded(n=4000)
        role = fold_membership(0, cohort, stratify_by=["view", "sex", "Cardiomegaly"])
        assert abs((role == "val").mean() - 0.12) < 0.02

    def test_explicit_val_stratification_is_honoured(self):
        cohort = folded(n=4000)
        role = fold_membership(0, cohort, stratify_by=["view", "sex", "Cardiomegaly"],
                               val_stratify_by=["view"])
        assert abs((role == "val").mean() - 0.12) < 0.02

    def test_validation_preserves_the_view_mix(self):
        """Validation sets the operating threshold, so its acquisition mix must match."""
        cohort = folded(n=8000)
        role = fold_membership(0, cohort, stratify_by=["view", "sex", "Cardiomegaly"])
        development = cohort[role != "test"]
        val = cohort[role == "val"]
        assert abs((val["view"] == "AP").mean() - (development["view"] == "AP").mean()) < 0.03

    def test_coarser_validation_still_hits_the_target_share(self):
        cohort = folded(n=6000)
        for k in range(5):
            role = fold_membership(k, cohort, stratify_by=["view", "sex", "Cardiomegaly"])
            assert abs((role == "val").mean() - 0.12) < 0.02


class TestAssignmentDependsOnPatientNotPosition:
    """Rebuilding a cohort must not reassign anyone.

    Fold assignment once permuted *positions* within each stratum, so a patient's
    fold depended on where they happened to sit in the table. Rebuilding the cohort -
    which can legitimately reorder rows - then silently reassigned every patient, and
    models were evaluated on patients they had trained on. Every count still looked
    correct, so nothing caught it: fold sizes stayed balanced, coverage stayed
    complete, and the out-of-fold check compared the predictions against the *new*
    assignment rather than the one training used.
    """

    def _cohort(self, n=4000, seed=0):
        rng = np.random.default_rng(seed)
        return pd.DataFrame({
            "patient_id": [f"p{i:05d}" for i in range(n)],
            "site": "mimic-cxr",
            "view": rng.choice(["AP", "PA"], n),
            "sex": rng.choice(["Female", "Male"], n),
            "age_bin": rng.choice(["18-39", "40-59", "60-79", "80+"], n),
            "Cardiomegaly": rng.binomial(1, 0.3, n).astype(float),
        })

    STRATIFY = ["view", "sex", "Cardiomegaly"]

    def test_fold_survives_a_row_reorder(self):
        cohort = self._cohort()
        shuffled = cohort.sample(frac=1, random_state=7).reset_index(drop=True)
        a = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        b = assign_folds(shuffled, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        merged = a[["patient_id", "fold"]].merge(
            b[["patient_id", "fold"]], on="patient_id", suffixes=("_a", "_b"))
        assert (merged.fold_a == merged.fold_b).all()

    @pytest.mark.parametrize("fold", range(5))
    def test_role_survives_a_row_reorder(self, fold):
        """Checked for every outer fold: one fold agreeing proves little."""
        cohort = self._cohort()
        shuffled = cohort.sample(frac=1, random_state=11).reset_index(drop=True)
        a = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        b = assign_folds(shuffled, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        role_a = fold_membership(fold, a, stratify_by=self.STRATIFY,
                                 val_stratify_by=["view", "sex"], seed=42)
        role_b = fold_membership(fold, b, stratify_by=self.STRATIFY,
                                 val_stratify_by=["view", "sex"], seed=42)
        merged = (a.assign(role=role_a.to_numpy())[["patient_id", "role"]]
                  .merge(b.assign(role=role_b.to_numpy())[["patient_id", "role"]],
                         on="patient_id", suffixes=("_a", "_b")))
        assert (merged.role_a == merged.role_b).all()

    @pytest.mark.parametrize("fold", range(5))
    def test_membership_fingerprint_survives_a_reorder_for_every_fold(self, fold):
        cohort = self._cohort()
        a = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        b = assign_folds(cohort.sample(frac=1, random_state=13).reset_index(drop=True),
                         is_training_site=True, stratify_by=self.STRATIFY, seed=42)
        role_a = fold_membership(fold, a, stratify_by=self.STRATIFY,
                                 val_stratify_by=["view", "sex"], seed=42)
        role_b = fold_membership(fold, b, stratify_by=self.STRATIFY,
                                 val_stratify_by=["view", "sex"], seed=42)
        assert membership_fingerprint(role_a, a, fold=fold) == \
               membership_fingerprint(role_b, b, fold=fold)

    def test_reordering_does_not_unbalance_the_folds(self):
        """The fix must not cost the balance the shuffling was there to provide."""
        cohort = self._cohort(n=6000)
        assigned = assign_folds(cohort, is_training_site=True,
                                stratify_by=self.STRATIFY, seed=42)
        sizes = assigned.fold.value_counts()
        assert (sizes.max() - sizes.min()) <= 5

    def test_a_different_seed_still_gives_a_different_assignment(self):
        """Determinism in row order, not determinism overall."""
        cohort = self._cohort()
        a = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        b = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=99)
        assert not (a.fold.to_numpy() == b.fold.to_numpy()).all()

    def test_adding_a_patient_invalidates_the_fingerprint(self):
        """A changed cohort *should* invalidate downstream artifacts.

        An earlier version of this test asserted that most patients keep their fold
        when one is added - the wrong property to want. A cohort that gains or loses
        a patient is a different population, and any checkpoint trained on the old one
        must be refused rather than partially reused. What matters is that the change
        is detected, not that it is small.
        """
        cohort = self._cohort(n=2000)
        extra = pd.DataFrame([{
            "patient_id": "p99999", "site": "mimic-cxr", "view": "AP",
            "sex": "Female", "age_bin": "40-59", "Cardiomegaly": 1.0,
        }])
        a = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        b = assign_folds(pd.concat([cohort, extra], ignore_index=True),
                         is_training_site=True, stratify_by=self.STRATIFY, seed=42)
        assert split_fingerprint(a) != split_fingerprint(b)

    def test_removing_a_patient_invalidates_the_fingerprint(self):
        cohort = self._cohort(n=2000)
        a = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        b = assign_folds(cohort.iloc[1:].reset_index(drop=True),
                         is_training_site=True, stratify_by=self.STRATIFY, seed=42)
        assert split_fingerprint(a) != split_fingerprint(b)


class TestSplitFingerprint:
    """An artifact must be tied to the partition it was produced under.

    Without this, a checkpoint is identified only by site and fold, so a model
    trained under one assignment can be evaluated under another. That is exactly what
    a cohort rebuild caused: every patient moved fold, and the balance, coverage and
    out-of-fold checks all passed because each compared the predictions against the
    *new* assignment rather than the one training had used.
    """

    def _cohort(self, n=2000, seed=0):
        rng = np.random.default_rng(seed)
        return pd.DataFrame({
            "patient_id": [f"p{i:05d}" for i in range(n)],
            "site": "mimic-cxr",
            "view": rng.choice(["AP", "PA"], n),
            "sex": rng.choice(["Female", "Male"], n),
            "Cardiomegaly": rng.binomial(1, 0.3, n).astype(float),
        })

    STRATIFY = ["view", "sex", "Cardiomegaly"]

    def _assigned(self, seed=42, **kwargs):
        return assign_folds(self._cohort(**kwargs), is_training_site=True,
                            stratify_by=self.STRATIFY, seed=seed)

    def test_survives_a_row_reorder(self):
        """It fixes who is in which fold, not how the table is ordered."""
        cohort = self._cohort()
        a = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        b = assign_folds(cohort.sample(frac=1, random_state=3).reset_index(drop=True),
                         is_training_site=True, stratify_by=self.STRATIFY, seed=42)
        assert split_fingerprint(a) == split_fingerprint(b)

    def test_changes_when_one_patient_moves(self):
        a = self._assigned()
        b = a.copy()
        b.loc[0, "fold"] = (b.loc[0, "fold"] + 1) % 5
        assert split_fingerprint(a) != split_fingerprint(b)

    def test_unrelated_columns_leave_it_alone(self):
        a = self._assigned()
        assert split_fingerprint(a) == split_fingerprint(a.assign(extra=1))

    def test_a_different_seed_gives_a_different_fingerprint(self):
        assert split_fingerprint(self._assigned(seed=42)) != \
               split_fingerprint(self._assigned(seed=99))

    def test_missing_fold_column_raises(self):
        with pytest.raises(SplitError, match="fold"):
            split_fingerprint(self._cohort())

    def test_the_same_patients_at_two_sites_do_not_collide(self):
        """Patient identifiers are unique within an institution, not across them."""
        assigned = self._assigned()
        elsewhere = assigned.assign(site="site-b")
        assert split_fingerprint(assigned) != split_fingerprint(elsewhere)

    def test_site_can_be_given_explicitly(self):
        assigned = self._assigned().drop(columns=["site"])
        assert split_fingerprint(assigned, site="mimic-cxr") != \
               split_fingerprint(assigned, site="site-b")

    def test_an_unscoped_fingerprint_is_refused(self):
        assigned = self._assigned().drop(columns=["site"])
        with pytest.raises(SplitError, match="site"):
            split_fingerprint(assigned)

    def test_a_mixed_site_cohort_is_refused(self):
        assigned = self._assigned()
        assigned.loc[:10, "site"] = "site-b"
        with pytest.raises(SplitError, match="spans"):
            split_fingerprint(assigned)

    def test_membership_fingerprints_differ_between_folds(self):
        cohort = self._assigned()
        prints = set()
        for fold in range(5):
            role = fold_membership(fold, cohort, stratify_by=self.STRATIFY,
                                   val_stratify_by=["view", "sex"], seed=42)
            prints.add(membership_fingerprint(role, cohort, fold=fold))
        assert len(prints) == 5

    def test_membership_fingerprint_is_stricter_than_the_split(self):
        """Two runs can agree on every fold and still disagree on validation."""
        cohort = self._assigned()
        role_a = fold_membership(0, cohort, stratify_by=self.STRATIFY,
                                 val_stratify_by=["view", "sex"], seed=42)
        role_b = fold_membership(0, cohort, stratify_by=self.STRATIFY,
                                 val_stratify_by=["view", "sex"], seed=99)
        assert membership_fingerprint(role_a, cohort) != \
               membership_fingerprint(role_b, cohort)

    def test_membership_fingerprint_survives_a_reorder(self):
        cohort = self._cohort()
        a = assign_folds(cohort, is_training_site=True,
                         stratify_by=self.STRATIFY, seed=42)
        b = assign_folds(cohort.sample(frac=1, random_state=5).reset_index(drop=True),
                         is_training_site=True, stratify_by=self.STRATIFY, seed=42)
        role_a = fold_membership(0, a, stratify_by=self.STRATIFY,
                                 val_stratify_by=["view", "sex"], seed=42)
        role_b = fold_membership(0, b, stratify_by=self.STRATIFY,
                                 val_stratify_by=["view", "sex"], seed=42)
        assert membership_fingerprint(role_a, a) == membership_fingerprint(role_b, b)

    def test_mismatched_length_raises(self):
        cohort = self._assigned()
        role = pd.Series(["train"] * (len(cohort) - 1))
        with pytest.raises(SplitError, match="same patients"):
            membership_fingerprint(role, cohort)


class TestOutOfFoldRefusesAForeignPartition:
    """The check that closes the loophole.

    Every other guard here is self-referential: it confirms the predictions are
    consistent with the partition passed in, not that the models were trained under
    it. A partition from a different seed satisfies all of them.
    """

    STRATIFY = ["view", "sex", "Cardiomegaly"]

    def _setup(self, seed):
        rng = np.random.default_rng(0)
        n = 1000
        cohort = pd.DataFrame({
            "patient_id": [f"p{i:04d}" for i in range(n)],
            "site": "mimic-cxr",
            "view": rng.choice(["AP", "PA"], n),
            "sex": rng.choice(["Female", "Male"], n),
            "Cardiomegaly": rng.binomial(1, 0.3, n).astype(float),
        })
        assigned = assign_folds(cohort, is_training_site=True,
                                stratify_by=self.STRATIFY, seed=seed)
        preds = {
            fold: pd.DataFrame({
                "patient_id": assigned[assigned.fold == fold].patient_id,
                "score": 0.5,
            })
            for fold in range(5)
        }
        return assigned, preds

    def test_matching_partition_passes(self):
        assigned, preds = self._setup(42)
        pooled = assemble_out_of_fold(
            preds, assigned, expected_fingerprint=split_fingerprint(assigned))
        assert len(pooled) == len(assigned)

    def test_a_foreign_partition_passes_every_other_check(self):
        """Why the fingerprint is necessary rather than belt-and-braces.

        Given its *own* fingerprint, a partition from a different seed satisfies every
        other guard - coverage, uniqueness, fold provenance. Only comparing against
        the partition the models were trained under distinguishes the two.
        """
        other, other_preds = self._setup(99)
        pooled = assemble_out_of_fold(
            other_preds, other, expected_fingerprint=split_fingerprint(other))
        assert len(pooled) == len(other)

    def test_the_fingerprint_cannot_be_omitted(self):
        """It was optional once, and that is how the failure survived."""
        assigned, preds = self._setup(42)
        with pytest.raises(TypeError):
            assemble_out_of_fold(preds, assigned)

    def test_an_empty_fingerprint_is_refused(self):
        """Not satisfiable by passing something falsy."""
        assigned, preds = self._setup(42)
        with pytest.raises(SplitFingerprintError, match="required"):
            assemble_out_of_fold(preds, assigned, expected_fingerprint="")

    def test_the_refusal_says_where_to_get_it(self):
        assigned, preds = self._setup(42)
        with pytest.raises(SplitFingerprintError, match="recorded on the checkpoints"):
            assemble_out_of_fold(preds, assigned, expected_fingerprint=None)

    def test_a_foreign_partition_is_refused_with_the_fingerprint(self):
        trained_on, _ = self._setup(42)
        other, other_preds = self._setup(99)
        with pytest.raises(SplitFingerprintError, match="not the one the"):
            assemble_out_of_fold(other_preds, other,
                                 expected_fingerprint=split_fingerprint(trained_on))

    def test_the_error_says_what_to_do(self):
        trained_on, _ = self._setup(42)
        other, other_preds = self._setup(99)
        with pytest.raises(SplitFingerprintError, match="Retrain"):
            assemble_out_of_fold(other_preds, other,
                                 expected_fingerprint=split_fingerprint(trained_on))