from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pxr.data.cohort import (
    CohortBuildError,
    apply_uncertain_policy,
    cohort_by_view,
    label_status_by_view,
)

LABELS = ["Edema", "Atelectasis"]


def raw_and_cohort(n=600, seed=0):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({"subject_id": 10_000_000 + np.arange(n),
                        "study_id": 50_000_000 + np.arange(n)})
    for label in LABELS:
        raw[label] = rng.choice([1.0, 0.0, -1.0, np.nan], n, p=[.3, .3, .15, .25])
    cohort = pd.DataFrame({
        "patient_id": raw.subject_id.astype(str),
        "study_id": raw.subject_id.astype(str) + "/" + raw.study_id.astype(str),
        "image_id": [f"i{i}" for i in range(n)],
        "view": rng.choice(["AP", "PA"], n),
        "sex": rng.choice(["Female", "Male"], n),
        "age": rng.integers(18, 100, n).astype(float),
    })
    resolved = apply_uncertain_policy(raw, LABELS, "nan")
    for label in LABELS:
        cohort[label] = resolved[label].to_numpy()
    return raw, cohort


class TestLabelStatus:
    def test_statuses_sum_to_the_view_size(self):
        raw, cohort = raw_and_cohort()
        table, checks = label_status_by_view(cohort, raw, LABELS)
        parts = table[["positive", "negative", "uncertain", "unmentioned", "unmatched",
                       "other_values"]].sum(axis=1)
        assert (parts == table.n).all()
        assert table.groupby("label").n.sum().eq(len(cohort)).all()
        assert bool(checks.consistent_with_cohort.iloc[0])

    def test_counts_match_the_raw_file(self):
        raw, cohort = raw_and_cohort()
        table, _ = label_status_by_view(cohort, raw, LABELS)
        row = table[(table.label == "Edema") & (table.view == "AP")].iloc[0]
        ap = cohort.view.to_numpy() == "AP"
        assert row.uncertain == int((raw.Edema.to_numpy()[ap] == -1).sum())
        assert row.unmentioned == int(raw.Edema.isna().to_numpy()[ap].sum())
        assert row.eligible == int(cohort.loc[ap, "Edema"].notna().sum())
        assert row.positive_share_of_eligible == pytest.approx(
            (cohort.loc[ap, "Edema"] == 1).mean() / cohort.loc[ap, "Edema"].notna().mean())

    def test_a_different_raw_file_is_flagged(self):
        raw, cohort = raw_and_cohort()
        tampered = raw.copy()
        tampered.loc[tampered.Edema == 1, "Edema"] = 0.0
        _, checks = label_status_by_view(cohort, tampered, LABELS)
        assert checks.Edema_mismatches.iloc[0] > 0
        assert not bool(checks.consistent_with_cohort.iloc[0])

    def test_unmatched_studies_are_counted_not_dropped(self):
        raw, cohort = raw_and_cohort()
        table, checks = label_status_by_view(cohort, raw.iloc[10:], LABELS)
        assert checks.unmatched_studies.iloc[0] == 10
        assert bool(checks.cohort_size_preserved.iloc[0])
        assert table.groupby("label").unmatched.sum().eq(10).all()

    def test_a_repeated_study_is_refused(self):
        raw, cohort = raw_and_cohort()
        with pytest.raises(CohortBuildError, match="repeats"):
            label_status_by_view(cohort, pd.concat([raw, raw.iloc[:1]]), LABELS)

    def test_the_cohort_is_not_modified(self):
        raw, cohort = raw_and_cohort()
        before = cohort.copy()
        label_status_by_view(cohort, raw, LABELS)
        pd.testing.assert_frame_equal(before, cohort)


class TestCohortByView:
    def test_counts_and_shares(self):
        _, cohort = raw_and_cohort()
        out = cohort_by_view(cohort, LABELS)
        summary = out["summary"].set_index("view")
        assert summary.loc["all", "n_patients"] == len(cohort)
        assert summary.loc["AP", "n_images"] + summary.loc["PA", "n_images"] == len(cohort)
        assert summary.loc["AP", "Edema_positive"] == int(
            ((cohort.view == "AP") & (cohort.Edema == 1)).sum())
        joint = out["joint"]
        assert joint.n.sum() == len(cohort)
        assert joint.groupby("view").share_within_view.sum().round(12).eq(1).all()
        assert out["checks"].duplicated_patient_id.iloc[0] == 0

    def test_out_of_band_ages_are_counted(self):
        _, cohort = raw_and_cohort()
        cohort.loc[cohort.index[:3], "age"] = [10.0, 130.0, np.nan]
        summary = cohort_by_view(cohort, LABELS)["summary"].set_index("view")
        assert summary.loc["all", "unbanded_age"] == 3
