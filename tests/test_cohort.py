from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from pxr.config import load_config
from pxr.data.cohort import (
    CohortBuildError,
    apply_uncertain_policy,
    build_cohort,
    canonical_image_key,
    verify_manifest,
)

REAL = "config/study_config.yaml"
CHEXPERT_LABELS = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
    "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices", "No Finding",
]


@pytest.fixture
def cfg():
    return load_config(REAL)


@pytest.fixture
def cfg_mimic(tmp_path):
    """Config supplying MIMIC-IV patients.csv, which the CXR release lacks."""
    data = yaml.safe_load(Path(REAL).read_text(encoding="utf-8"))
    data["sites"]["mimic-cxr"]["metadata_files"]["patients"] = "patients.csv"
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(p)


# --------------------------- synthetic metadata ---------------------------- #


def write_mimic(d, records, labels, patients):
    pd.DataFrame(records).to_csv(d / "mimic-cxr-2.0.0-metadata.csv", index=False)
    pd.DataFrame(labels).to_csv(d / "mimic-cxr-2.0.0-chexpert.csv", index=False)
    pd.DataFrame(patients).to_csv(d / "patients.csv", index=False)


def mimic_label_row(sid, stid, **positives):
    row = {"subject_id": sid, "study_id": stid}
    row.update({lab: 0.0 for lab in CHEXPERT_LABELS})
    for lab, val in positives.items():
        row[lab.replace("_", " ")] = val
    return row


def simple_mimic(d, n=1, *, view="PA", sex="M", age=50, positives=None, start=1):
    """One AP/PA MIMIC patient per index, with labels the caller can steer.

    Ported from the fixtures the earlier multi-site design used. Keeping these
    behaviours under test matters more than the dataset that happened to exercise
    them: manifest matching, age bounds, No Finding derivation and provenance
    stamping are all MIMIC concerns now.
    """
    positives = positives or {}
    records, labels, patients = [], [], []
    for k in range(start, start + n):
        records.append({"dicom_id": f"i{k}", "subject_id": k, "study_id": 100 + k,
                        "ViewPosition": view, "StudyDate": 20160101})
        labels.append(mimic_label_row(k, 100 + k, **positives))
        patients.append({"subject_id": k, "gender": sex, "anchor_age": age,
                         "anchor_year": 2016})
    write_mimic(d, records, labels, patients)
    return [f"i{k}" for k in range(start, start + n)]


# --------------------------- generic behaviour -------------------------------------- #


class TestMIMIC:
    def _write(self, d):
        write_mimic(
            d,
            records=[
                {"dicom_id": "i1", "subject_id": 10, "study_id": 100,
                 "ViewPosition": "AP", "StudyDate": 20160101},
                {"dicom_id": "i2", "subject_id": 11, "study_id": 200,
                 "ViewPosition": "LATERAL", "StudyDate": 20150101},
                {"dicom_id": "i3", "subject_id": 12, "study_id": 300,
                 "ViewPosition": "PA", "StudyDate": 20150101},
                {"dicom_id": "i4", "subject_id": 13, "study_id": 400,
                 "ViewPosition": "PA", "StudyDate": 20150101},
            ],
            labels=[
                mimic_label_row(10, 100, Cardiomegaly=1.0),
                mimic_label_row(11, 200, No_Finding=1.0),
                mimic_label_row(12, 300, No_Finding=1.0),
                # Leave subject 13 / study 400 unlabelled to exercise join attrition.
            ],
            patients=[
                {"subject_id": s, "gender": "F", "anchor_age": 50, "anchor_year": 2015}
                for s in (10, 11, 12, 13)
            ],
        )

    def test_unconfigured_patients_file_raises(self, tmp_path):
        """MIMIC-CXR carries no age or sex; without MIMIC-IV the build must stop."""
        data = yaml.safe_load(Path(REAL).read_text(encoding="utf-8"))
        data["sites"]["mimic-cxr"]["metadata_files"]["patients"] = None
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(data), encoding="utf-8")
        cfg_no_demo = load_config(p)
        self._write(tmp_path)
        with pytest.raises(CohortBuildError, match="patients.csv"):
            build_cohort("mimic-cxr", cfg_no_demo, tmp_path, image_manifest=["i1"])

    def test_labels_come_from_the_images_own_study(self, cfg_mimic, tmp_path):
        """A patient must not inherit labels pooled across their other studies."""
        write_mimic(
            tmp_path,
            records=[
                {"dicom_id": "a", "subject_id": 10, "study_id": 100,
                 "ViewPosition": "AP", "StudyDate": 20150101},
                {"dicom_id": "b", "subject_id": 20, "study_id": 200,
                 "ViewPosition": "PA", "StudyDate": 20160101},
            ],
            labels=[mimic_label_row(10, 100, Cardiomegaly=1.0),
                    mimic_label_row(20, 200, No_Finding=1.0)],
            patients=[{"subject_id": s, "gender": "M", "anchor_age": 60, "anchor_year": 2015}
                      for s in (10, 20)],
        )
        c = build_cohort("mimic-cxr", cfg_mimic, tmp_path, image_manifest=["a", "b"]).cohort
        a = c[c.image_id == "a"].iloc[0]
        assert a["Cardiomegaly"] == 1.0 and a["No Finding"] == 0.0
        b = c[c.image_id == "b"].iloc[0]
        assert b["No Finding"] == 1.0 and b["Cardiomegaly"] == 0.0

    def test_age_derived_from_anchor_and_study_year(self, cfg_mimic, tmp_path):
        self._write(tmp_path)
        c = build_cohort("mimic-cxr", cfg_mimic, tmp_path, image_manifest=["i1"]).cohort
        assert c.iloc[0]["age"] == 51.0     # Verify age from anchor 50 in 2015.

    def test_join_attrition_recorded_with_projection_breakdown(self, cfg_mimic, tmp_path):
        self._write(tmp_path)
        res = build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                           image_manifest=["i1", "i2", "i3"], min_manifest_match_rate=0.5)
        note = res.flow.to_frame().set_index("step").loc["labels_joined", "note"]
        assert "1 image rows had no study-level label" in note
        assert "PA" in note

    def test_lateral_excluded_and_counted_separately(self, cfg_mimic, tmp_path):
        self._write(tmp_path)
        res = build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                           image_manifest=["i1", "i2", "i3"], min_manifest_match_rate=0.5)
        assert set(res.cohort.image_id) == {"i1", "i3"}
        summary = res.exclusion_summary().set_index("outcome")["n_images"]
        assert summary["lateral"] == 1

    def test_nonstandard_projection_separated_from_missing(self, cfg_mimic, tmp_path):
        write_mimic(
            tmp_path,
            records=[
                {"dicom_id": "x", "subject_id": 10, "study_id": 100,
                 "ViewPosition": "AP AXIAL", "StudyDate": 20150101},
                {"dicom_id": "y", "subject_id": 11, "study_id": 200,
                 "ViewPosition": None, "StudyDate": 20150101},
            ],
            labels=[mimic_label_row(10, 100), mimic_label_row(11, 200)],
            patients=[{"subject_id": s, "gender": "M", "anchor_age": 60, "anchor_year": 2015}
                      for s in (10, 11)],
        )
        res = build_cohort("mimic-cxr", cfg_mimic, tmp_path, image_manifest=["x", "y"])
        summary = res.exclusion_summary().set_index("outcome")["n_images"]
        assert summary["view_nonstandard"] == 1
        assert summary["view_missing"] == 1
        assert res.cohort.empty


# --------------------------- manifest matching ---------------------------- #


class TestManifest:
    def test_canonical_key_strips_path_and_extension(self):
        keys = canonical_image_key(pd.Series(["a/b/c.jpg", "d.PNG", "plain"]))
        assert list(keys) == ["c", "d", "plain"]

    def test_manifest_restricts_cohort_to_held_images(self, cfg_mimic, tmp_path):
        simple_mimic(tmp_path, n=5)
        res = build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                           image_manifest=["i2.jpg", "i4.jpg"])
        assert set(res.cohort.image_id) == {"i2", "i4"}

    def test_extension_mismatch_still_matches(self, cfg_mimic, tmp_path):
        """Held names without extensions must match metadata identifiers."""
        simple_mimic(tmp_path, n=1)
        res = build_cohort("mimic-cxr", cfg_mimic, tmp_path, image_manifest=["i1"])
        assert len(res.cohort) == 1

    def test_low_match_rate_raises(self, cfg_mimic, tmp_path):
        simple_mimic(tmp_path, n=1)
        with pytest.raises(CohortBuildError, match="matched a metadata row"):
            build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                         image_manifest=[f"absent{i}.jpg" for i in range(19)] + ["i1.jpg"])

    def test_empty_manifest_raises(self, cfg_mimic, tmp_path):
        simple_mimic(tmp_path, n=1)
        with pytest.raises(CohortBuildError, match="empty"):
            build_cohort("mimic-cxr", cfg_mimic, tmp_path, image_manifest=[])

    def test_absent_manifest_warns(self, cfg_mimic, tmp_path):
        simple_mimic(tmp_path, n=1)
        with pytest.warns(UserWarning, match="defined by metadata"):
            res = build_cohort("mimic-cxr", cfg_mimic, tmp_path)
        assert any("image_manifest" in w for w in res.warnings)


class TestIntegrityAndReporting:
    def test_duplicate_patient_raises_rather_than_selecting(self, cfg_mimic, tmp_path):
        """Selection happened upstream; this build must not silently choose."""
        write_mimic(
            tmp_path,
            records=[{"dicom_id": f"i{k}", "subject_id": 7, "study_id": 100 + k,
                      "ViewPosition": "PA", "StudyDate": 20160101} for k in (1, 2)],
            labels=[mimic_label_row(7, 101), mimic_label_row(7, 102)],
            patients=[{"subject_id": 7, "gender": "M", "anchor_age": 50,
                       "anchor_year": 2016}],
        )
        with pytest.raises(CohortBuildError, match="more than one retained image"):
            build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                         image_manifest=["i1.jpg", "i2.jpg"])

    def test_flow_reports_every_stage(self, cfg_mimic, tmp_path):
        ids = simple_mimic(tmp_path, n=5)
        res = build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                           image_manifest=[f"{i}.jpg" for i in ids])
        steps = set(res.flow.to_frame().step)
        assert {"metadata_rows", "manifest_matched", "retained", "final"} <= steps

    def test_audit_retains_rows_the_cohort_drops(self, cfg_mimic, tmp_path):
        write_mimic(
            tmp_path,
            records=[{"dicom_id": f"i{k}", "subject_id": k, "study_id": 100 + k,
                      "ViewPosition": "PA", "StudyDate": 20160101} for k in (1, 2)],
            labels=[mimic_label_row(1, 101), mimic_label_row(2, 102)],
            patients=[{"subject_id": 1, "gender": "M", "anchor_age": 411,
                       "anchor_year": 2016},
                      {"subject_id": 2, "gender": "M", "anchor_age": 50,
                       "anchor_year": 2016}],
        )
        res = build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                           image_manifest=["i1.jpg", "i2.jpg"])
        assert len(res.audit) == 2 and len(res.cohort) == 1
        assert set(res.audit.columns) >= {"sex", "age", "view_raw", "outcome", "site"}

    def test_provenance_stamped(self, cfg_mimic, tmp_path):
        simple_mimic(tmp_path, n=1)
        c = build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                         image_manifest=["i1.jpg"]).cohort
        assert set(c.site) == {"mimic-cxr"}
        assert set(c.config_hash) == {cfg_mimic.cohort_hash}


class TestNoFindingDerivation:
    """No Finding is derived from observed pathologies, excluding equipment."""

    def _build(self, cfg_mimic, tmp_path, **positives):
        simple_mimic(tmp_path, n=1, positives=positives)
        return build_cohort("mimic-cxr", cfg_mimic, tmp_path,
                            image_manifest=["i1.jpg"]).cohort

    def test_derived_zero_when_a_pathology_is_positive(self, cfg_mimic, tmp_path):
        """Derivation overrides the labeller, which contradicts itself."""
        c = self._build(cfg_mimic, tmp_path, Cardiomegaly=1.0, No_Finding=1.0)
        assert c.iloc[0]["No Finding"] == 0.0

    def test_derived_one_when_no_pathology_is_positive(self, cfg_mimic, tmp_path):
        c = self._build(cfg_mimic, tmp_path)
        assert c.iloc[0]["No Finding"] == 1.0

    def test_equipment_alone_does_not_make_a_radiograph_abnormal(self, cfg_mimic, tmp_path):
        """A support device is hardware, not a finding."""
        c = self._build(cfg_mimic, tmp_path, Support_Devices=1.0)
        assert c.iloc[0]["No Finding"] == 1.0

    def test_unmodelled_pathology_still_blocks_no_finding(self, cfg_mimic, tmp_path):
        """Lung Opacity is observed but not analysed - the image is still abnormal."""
        c = self._build(cfg_mimic, tmp_path, Lung_Opacity=1.0)
        assert c.iloc[0]["No Finding"] == 0.0


class TestHarmonisationAndBins:
    def test_many_to_one_harmonisation_rejected(self, tmp_path):
        """Two source labels onto one target needs an explicit aggregation rule."""
        data = yaml.safe_load(Path(REAL).read_text(encoding="utf-8"))
        data["sites"]["mimic-cxr"]["metadata_files"]["patients"] = "patients.csv"
        data["labels"]["harmonisation"]["chexpert14"] = {
            "Lung Opacity": "Consolidation", "Lung Lesion": "Consolidation",
        }
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(data), encoding="utf-8")
        cfg2 = load_config(p)
        simple_mimic(tmp_path, n=1)
        with pytest.raises(CohortBuildError, match="same target"):
            build_cohort("mimic-cxr", cfg2, tmp_path, image_manifest=["i1.jpg"])

    def test_bins_not_covering_eligible_ages_rejected_at_config_layer(self, tmp_path):
        """An eligible age with no bin would vanish from age-stratified analyses."""
        from pxr.config import ConfigError

        data = yaml.safe_load(Path(REAL).read_text(encoding="utf-8"))
        data["demographics"]["age_bins"] = {"edges": [18, 40, 60], "labels": ["18-39", "40-59"]}
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(ConfigError, match="cohort.age_max"):
            load_config(p)

    def test_unknown_uncertain_policy_raises(self):
        with pytest.raises(CohortBuildError, match="uncertain_policy"):
            apply_uncertain_policy(pd.DataFrame({"A": [1.0]}), ["A"], "invent")

    def test_only_minus_one_is_altered(self):
        out = apply_uncertain_policy(pd.DataFrame({"A": [1.0, 0.0, -1.0, None]}), ["A"], "u_zeros")
        assert list(out.A[:3]) == [1.0, 0.0, 0.0] and pd.isna(out.A[3])


class TestImageKeyDepth:
    def test_depth_keeps_path_components(self):
        keys = canonical_image_key(pd.Series(["root/patient1/study1/view1.jpg"]), depth=3)
        assert list(keys) == ["patient1/study1/view1"]

    def test_chexpert_filenames_collapse_at_depth_one(self):
        """Why a site may declare depth > 1: the filename alone is not unique."""
        paths = pd.Series([
            "archive/patient00001/study1/view1_frontal.jpg",
            "archive/patient00002/study1/view1_frontal.jpg",
        ])
        assert canonical_image_key(paths, depth=1).nunique() == 1
        assert canonical_image_key(paths, depth=3).nunique() == 2

    def test_backslash_paths_normalised(self):
        keys = canonical_image_key(pd.Series([r"a\\b\\c.jpg"]), depth=1)
        assert list(keys) == ["c"]

    def test_zero_depth_rejected(self):
        with pytest.raises(CohortBuildError, match="depth"):
            canonical_image_key(pd.Series(["a.jpg"]), depth=0)


class TestVerifyManifest:
    """Pre-build reconciliation: a silent partial match is worse than a refusal."""

    def test_clean_manifest_passes_every_check(self, cfg_mimic, tmp_path):
        ids = simple_mimic(tmp_path, n=5)
        report = verify_manifest("mimic-cxr", cfg_mimic, tmp_path,
                                 [f"{i}.jpg" for i in ids])
        assert report.ok.all(), report.to_string(index=False)

    def test_extension_difference_does_not_fail_verification(self, cfg_mimic, tmp_path):
        simple_mimic(tmp_path, n=1)
        report = verify_manifest("mimic-cxr", cfg_mimic, tmp_path, ["i1.png"])
        assert report.set_index("check").loc["held_matched", "ok"]

    def test_unmatched_names_flagged_before_building(self, cfg_mimic, tmp_path):
        simple_mimic(tmp_path, n=1)
        report = verify_manifest("mimic-cxr", cfg_mimic, tmp_path,
                                 ["i1.jpg"] + [f"ghost{i}.jpg" for i in range(9)])
        row = report.set_index("check").loc["held_matched"]
        assert not row.ok and "ghost" in row.note

    def test_empty_manifest_raises(self, cfg_mimic, tmp_path):
        simple_mimic(tmp_path, n=1)
        with pytest.raises(CohortBuildError, match="empty"):
            verify_manifest("mimic-cxr", cfg_mimic, tmp_path, [])
