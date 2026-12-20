"""Manifest-driven cohort construction."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from pxr.config import Config

__all__ = [
    "CohortBuildError",
    "allowed_views",
    "CohortBuildResult",
    "CohortFlow",
    "apply_uncertain_policy",
    "build_cohort",
    "canonical_image_key",
    "cohort_by_view",
    "label_status_by_view",
    "load_site_metadata",
    "verify_manifest",
]

_NO_FINDING = "No Finding"

LATERAL_CODES: frozenset[str] = frozenset({"LATERAL", "LL", "RL"})


def allowed_views(cfg: Config) -> frozenset[str]:
    """Acquisition codes eligible for the cohort, from ``cohort.allowed_views``.

    Read from configuration rather than hardcoded because these codes *are* the
    study exposure: ``analysis.exposure_levels`` names the same two, and the config
    loader refuses a configuration in which the two disagree. One authoritative
    source, checked, rather than a constant that silently outranks the config.
    """
    return frozenset(str(v).strip().upper() for v in cfg.cohort["allowed_views"])


class CohortBuildError(RuntimeError):
    """Raised when the images and metadata cannot be assembled into a cohort."""


@dataclass
class CohortFlow:
    """Image counts at each construction step, for the Methods flow diagram."""

    site: str
    steps: list[dict] = field(default_factory=list)

    def record(
        self, step: str, n_images: int, n_patients: int, note: str = "", kind: str = "population"
    ) -> None:
        """Record a step.

        ``kind="population"`` rows carry the surviving count and form the attrition
        chain; ``kind="exclusion"`` rows carry how many images left for one specific
        reason. Keeping them distinct means the attrition arithmetic stays coherent
        when several exclusion reasons are reported side by side.
        """
        self.steps.append(
            {
                "site": self.site,
                "step": step,
                "kind": kind,
                "n_images": n_images,
                "n_patients": n_patients,
                "note": note,
            }
        )

    def record_frame(self, step: str, df: pd.DataFrame, note: str = "") -> None:
        self.record(
            step,
            len(df),
            int(df["patient_id"].nunique()) if "patient_id" in df.columns else 0,
            note,
        )

    def to_frame(self) -> pd.DataFrame:
        """Flow as a table; ``n_dropped`` is computed over population steps only."""
        out = pd.DataFrame(self.steps)
        if out.empty:
            return out
        population = out["kind"] == "population"
        out["n_dropped"] = pd.NA
        out.loc[population, "n_dropped"] = (
            -out.loc[population, "n_images"].diff().fillna(0)
        ).astype("Int64")
        return out

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return self.to_frame().to_string(index=False)


@dataclass
class CohortBuildResult:
    """Everything a cohort build produces.

    Attributes
    ----------
    cohort
        The analysis table: one row per patient, frontal AP/PA only, labels drawn
        from each image's own study.
    flow
        Step-by-step counts including manifest match rate and every exclusion
        reason. Becomes the Methods flow diagram.
    audit
        Every matched image *before* view and demographic filtering, with its raw
        projection value, exclusion outcome, and demographics retained - so the
        distribution of exclusions across groups can be examined rather than
        assumed benign.
    warnings
        Non-fatal integrity notes (e.g. source label vocabulary drift), recorded
        rather than only emitted so a notebook can surface them.
    """

    cohort: pd.DataFrame
    flow: CohortFlow
    audit: pd.DataFrame
    warnings: list[str] = field(default_factory=list)

    def exclusion_summary(self) -> pd.DataFrame:
        """Counts per exclusion outcome, optionally read alongside the audit."""
        if "outcome" not in self.audit.columns:  # pragma: no cover - defensive
            return pd.DataFrame()
        return (
            self.audit.groupby("outcome", observed=True)
            .size()
            .rename("n_images")
            .reset_index()
            .sort_values("n_images", ascending=False, ignore_index=True)
        )


# --- Helpers ---


def canonical_image_key(
    values: pd.Series, depth: int = 1, pattern: str | None = None
) -> pd.Series:
    """Reduce image identifiers to one comparable form.

    MIMIC-CXR names images by a bare ``dicom_id`` in its metadata, while the image
    archive lists them as paths such as
    ``files/p10/p10000032/s50414267/<dicom_id>.jpg``. The two denote the same
    radiograph yet do not match as strings. This keeps the last ``depth`` path
    components, drops any file extension, and lowercases the result, giving one
    representation used on **both** sides of every comparison.

    ``depth`` is declared per site (``sites.<site>.image_key_depth``) and is 1 for
    MIMIC, whose ``dicom_id`` is unique on its own. It is configurable because a
    depth too shallow for a naming scheme would silently collapse many images onto
    one key - which ``build_cache`` refuses rather than accepts.

    ``pattern`` (``sites.<site>.image_key_pattern``) takes precedence when set, for
    archives whose separators or prefixes differ from the metadata: the capture
    groups are joined to form the key. MIMIC does not need it.

    Examples
    --------
    >>> list(canonical_image_key(pd.Series(["a/b/c.jpg", "d.PNG", "plain"])))
    ['c', 'd', 'plain']
    >>> list(canonical_image_key(pd.Series(["root/patient1/study1/view1.jpg"]), depth=3))
    ['patient1/study1/view1']
    """
    if depth < 1:
        raise CohortBuildError(f"image key depth must be >= 1, got {depth}")
    text = values.astype("string").str.replace(r"\\", "/", regex=True)

    if pattern is not None:
        if re.compile(pattern).groups == 0:
            raise CohortBuildError(f"image_key_pattern {pattern!r} has no capture groups")
        extracted = text.str.extract(pattern)
        joined = extracted.iloc[:, 0].astype("string")
        for col in extracted.columns[1:]:
            joined = joined + "_" + extracted[col].astype("string")
        return joined.str.lower()

    tail = text.str.rsplit("/", n=depth).str[-depth:].str.join("/")
    return tail.str.replace(r"\.[A-Za-z0-9]+$", "", regex=True).str.lower()


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise CohortBuildError(f"required metadata file not found: {path}")
    return pd.read_csv(path, low_memory=False)


def _require_columns(df: pd.DataFrame, columns: Iterable[str], site: str, what: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise CohortBuildError(
            f"{site}: {what} is missing expected column(s) {missing}. Present: "
            f"{sorted(df.columns)[:12]}..."
        )


def _require_schema(df: pd.DataFrame, cfg: Config, site: str) -> list[str]:
    """Every configured source observation must exist - never silently narrowed.

    The No Finding integrity guard reasons over the full observation schema, so a
    quietly dropped label column would weaken a check the study depends on.
    """
    expected = cfg.observation_schema(site)
    missing = [lab for lab in expected if lab not in df.columns]
    if missing:
        raise CohortBuildError(
            f"{site}: configured observation labels absent from the metadata: {missing}. "
            "Either the wrong file was loaded or labels.observation_schema is stale."
        )
    return expected


# --- Site loaders ---


def _load_mimic(cfg: Config, metadata_dir: Path, flow: CohortFlow) -> pd.DataFrame:
    """MIMIC-CXR: image records + that study's labels + MIMIC-IV demographics.

    Join attrition is measured rather than absorbed: unmatched rows are counted and
    broken down by projection, because label-join failure concentrated in one
    projection would distort the acquisition distribution before analysis begins.
    """
    files = cfg.sites["mimic-cxr"]["metadata_files"]
    records = _read_csv(metadata_dir / files["records"])
    labels = _read_csv(metadata_dir / files["labels"])
    _require_columns(records, ["dicom_id", "subject_id", "study_id", "ViewPosition"],
                     "mimic-cxr", "records file")
    _require_columns(labels, ["subject_id", "study_id"], "mimic-cxr", "label file")
    _require_schema(labels, cfg, "mimic-cxr")

    patients_name = files.get("patients")
    if not patients_name:
        raise CohortBuildError(
            "mimic-cxr requires MIMIC-IV patients.csv for age and sex (the CXR release "
            "carries neither); set sites['mimic-cxr'].metadata_files.patients"
        )
    patients = _read_csv(metadata_dir / patients_name)
    _require_columns(patients, ["subject_id", "gender", "anchor_age", "anchor_year"],
                     "mimic-cxr", "MIMIC-IV patients file")

    flow.record("metadata_rows", len(records), int(records["subject_id"].nunique()),
                files["records"])

    probed = records.merge(
        labels, on=["subject_id", "study_id"], how="left", validate="m:1", indicator=True
    )
    unmatched = probed[probed["_merge"] == "left_only"]
    note = f"{len(unmatched)} image rows had no study-level label"
    if len(unmatched):
        note += f"; unmatched by projection: {unmatched['ViewPosition'].value_counts().to_dict()}"
    merged = probed[probed["_merge"] == "both"].drop(columns="_merge")
    flow.record("labels_joined", len(merged), int(merged["subject_id"].nunique()), note)

    probed = merged.merge(
        patients[["subject_id", "gender", "anchor_age", "anchor_year"]],
        on="subject_id", how="left", validate="m:1", indicator=True,
    )
    n_no_demo = int((probed["_merge"] == "left_only").sum())
    merged = probed[probed["_merge"] == "both"].drop(columns="_merge")
    flow.record(
        "demographics_joined", len(merged), int(merged["subject_id"].nunique()),
        f"{n_no_demo} image rows had no MIMIC-IV demographic record",
    )

    if "StudyDate" in merged.columns:
        study_year = pd.to_datetime(
            merged["StudyDate"].astype(str), format="%Y%m%d", errors="coerce"
        ).dt.year
        age = merged["anchor_age"] + (study_year - merged["anchor_year"])
    else:
        warnings.warn(
            "mimic-cxr: StudyDate absent, so age is the MIMIC-IV anchor age rather than "
            "age at the time of the study",
            stacklevel=2,
        )
        age = merged["anchor_age"]

    out = pd.DataFrame(
        {
            "patient_id": merged["subject_id"].astype(str),
            "study_id": merged["subject_id"].astype(str) + "/" + merged["study_id"].astype(str),
            "image_id": merged["dicom_id"].astype(str),
            "view_raw": merged["ViewPosition"].astype("string").str.strip().str.upper(),
            "is_frontal": ~merged["ViewPosition"]
            .astype("string")
            .str.strip()
            .str.upper()
            .isin(LATERAL_CODES),
            "sex": merged["gender"].map({"M": "Male", "F": "Female"}).astype("string"),
            "age": pd.to_numeric(age, errors="coerce"),
        }
    )
    return pd.concat([out, merged[cfg.observation_schema("mimic-cxr")].astype(float)], axis=1)


_LOADERS = {"mimic-cxr": _load_mimic}


def load_site_metadata(
    site: str, cfg: Config, metadata_dir: str | Path, flow: CohortFlow | None = None
) -> pd.DataFrame:
    """Load one site's metadata into the common intermediate schema."""
    if site not in _LOADERS:
        raise CohortBuildError(f"no loader for site {site!r}; known: {sorted(_LOADERS)}")
    return _LOADERS[site](cfg, Path(metadata_dir), flow or CohortFlow(site=site))


# --- Shared pipeline ---


def apply_uncertain_policy(df: pd.DataFrame, labels: Iterable[str], policy: str) -> pd.DataFrame:
    """Resolve uncertain labels (-1) from the CheXbert label vocabulary.

    ``nan``     -1 becomes NaN; the image leaves that label's denominator (primary).
    ``u_zeros`` -1 becomes 0; the pre-registered sensitivity variant.
    """
    if policy not in ("nan", "u_zeros"):
        raise CohortBuildError(f"unknown uncertain_policy: {policy!r}")
    out = df.copy()
    replacement = float("nan") if policy == "nan" else 0.0
    for lab in labels:
        if lab not in out.columns:
            continue
        try:
            numeric = pd.to_numeric(out[lab])
        except (TypeError, ValueError) as exc:
            raise CohortBuildError(
                f"label column {lab!r} is not numeric ({out[lab].dtype}), so the "
                f"uncertain policy cannot be applied to it: {exc}"
            ) from exc
        out[lab] = numeric.where(numeric != -1.0, replacement)
    return out


def _harmonise(df: pd.DataFrame, cfg: Config, site: str) -> pd.DataFrame:
    """Rename source label columns to analysis names, one-to-one only."""
    renames = cfg.harmonisation(site)
    if not renames:
        return df
    targets = list(renames.values())
    if len(targets) != len(set(targets)):
        raise CohortBuildError(
            f"{site}: harmonisation maps several source labels onto the same target "
            f"({renames}); a many-to-one mapping needs an explicit aggregation rule"
        )
    clashes = [new for old, new in renames.items() if new in df.columns and old in df.columns]
    if clashes:
        raise CohortBuildError(
            f"{site}: harmonisation would overwrite existing column(s) {clashes}"
        )
    return df.rename(columns=renames)


def _classify(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """Assign each image exactly one outcome, so exclusion reasons never conflate."""
    view = df["view_raw"]
    frontal = df["is_frontal"].fillna(True).astype(bool)
    has_demo = df["sex"].isin(cfg.demographics["sex_categories"]) & df["age"].notna()
    rules = cfg.cohort
    if rules.get("adults_only"):
        has_demo &= df["age"].between(rules["age_min"], rules["age_max"])

    outcome = pd.Series("retained", index=df.index, dtype="object")
    outcome[~frontal] = "lateral"
    outcome[frontal & view.isna()] = "view_missing"
    eligible = allowed_views(cfg)
    outcome[frontal & view.notna() & ~view.isin(eligible)] = "view_nonstandard"
    outcome[(outcome == "retained") & ~has_demo] = "demographics_missing"
    return outcome


def _assign_age_bin(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Bin age, requiring every eligible age to land in exactly one bin."""
    out = df.copy()
    out["age_bin"] = pd.cut(
        out["age"], bins=cfg.age_bin_edges, labels=cfg.age_bin_labels,
        right=False, include_lowest=True,
    ).astype("string")
    unbinned = out["age"].notna() & out["age_bin"].isna()
    if unbinned.any():
        raise CohortBuildError(
            f"{int(unbinned.sum())} rows have a valid age but no age_bin "
            f"(ages {sorted(out.loc[unbinned, 'age'].unique())[:5]}); "
            f"demographics.age_bins edges {cfg.age_bin_edges} do not cover the eligible range"
        )
    return out

NON_PATHOLOGY_OBSERVATIONS: frozenset[str] = frozenset({"Support Devices"})


def _derive_no_finding(df: pd.DataFrame, cfg: Config, site: str) -> pd.DataFrame:
    """Derive ``No Finding`` from every observed pathology, not just the analysed ones.

    The labeller's own ``No Finding`` cannot be used: CheXbert asserts it while also
    marking pathologies positive, and it never asserts the negation, so the column
    has no negative class and cannot support an error rate.

    Derivation rule (pre-specified): ``No Finding = 0`` where any observed pathology
    is positive, ``1`` otherwise. The derivation spans the site's **full observation
    schema** rather than the analysed subset, because an image reported as showing a
    lung opacity or a fracture is not a normal radiograph merely because those
    findings fall outside this study's label set. Equipment observations
    (:data:`NON_PATHOLOGY_OBSERVATIONS`) are excluded: a support device is hardware,
    not a finding.

    A stricter rule - requiring every pathology to be *explicitly* negative - was
    considered and rejected on the data: these labels are mention-based, so no image
    in the cohort carries an explicit negative across all pathologies and the strict
    rule yields zero positives. "Not mentioned" is therefore read as "not
    asserted positive", which the Methods must state: No Finding here means *no
    pathology was reported*, not *the radiograph was verified normal*.
    """
    observed = [
        cfg.harmonisation(site).get(lab, lab) for lab in cfg.observation_schema(site)
    ]
    pathologies = [
        lab for lab in observed
        if lab != _NO_FINDING and lab not in NON_PATHOLOGY_OBSERVATIONS and lab in df.columns
    ]
    if not pathologies:  # pragma: no cover - defensive
        return df
    out = df.copy()

    out[_NO_FINDING] = (~(out[pathologies] == 1).any(axis=1)).astype(float)
    return out


def verify_manifest(
    site: str,
    cfg: Config,
    metadata_dir: str | Path,
    image_manifest: Iterable[str],
) -> pd.DataFrame:
    """Check that held image names reconcile with site metadata, before building.

    Run this first. A cohort build that silently matches a fraction of the held
    images is far more damaging than one that refuses to start, and the usual cause
    is an identifier-representation difference rather than absent metadata - held
    Archive names may be flattened or prefixed relative to the metadata,
    ``Path`` keeps directories.

    Returns
    -------
    DataFrame
        One row per check with its value and a pass/fail verdict:
        held images, parse rate against ``image_key_pattern``, key uniqueness,
        metadata rows, and the match rate in both directions.

    Examples
    --------
    >>> verify_manifest("mimic-cxr", cfg, "data/metadata/mimic-cxr", names)  # doctest: +SKIP
    """
    names = pd.Series(sorted(set(image_manifest)), dtype="string")
    if names.empty:
        raise CohortBuildError(f"{site}: image_manifest is empty")

    min_match_rate = float(cfg.cohort.get("min_manifest_match_rate", 0.95))
    spec = cfg.sites[site]
    depth = int(spec.get("image_key_depth", 1))
    pattern = spec.get("image_key_pattern")

    held_keys = canonical_image_key(names, depth, pattern)
    n_unparsed = int(held_keys.isna().sum())
    held = set(held_keys.dropna())

    meta = load_site_metadata(site, cfg, metadata_dir, CohortFlow(site=site))
    meta_keys = canonical_image_key(meta["image_id"], depth, pattern)
    available = set(meta_keys.dropna())

    matched = held & available
    unmatched_examples = sorted(held - available)[:3]

    checks = [
        ("held_images", len(names), True, ""),
        (
            "manifest_parsed",
            f"{1 - n_unparsed / len(names):.1%}",
            n_unparsed == 0,
            f"{n_unparsed:,} names did not match image_key_pattern" if n_unparsed else "",
        ),
        (
            "keys_unique",
            len(held),
            len(held) == len(names) - n_unparsed,
            "distinct images collapse onto one key - the key is too coarse"
            if len(held) != len(names) - n_unparsed
            else "",
        ),
        ("metadata_rows", len(meta), len(meta) > 0, ""),
        (
            "held_matched",
            f"{len(matched) / len(held):.1%}" if held else "0.0%",
            bool(held) and len(matched) / len(held) >= min_match_rate,
            f"unmatched e.g. {unmatched_examples}" if unmatched_examples else "",
        ),
        (
            "metadata_covered",
            f"{len(matched) / len(available):.1%}" if available else "0.0%",
            True,
            "share of metadata rows that are held (low is expected after selection)",
        ),
    ]
    return pd.DataFrame(checks, columns=["check", "value", "ok", "note"])


def build_cohort(
    site: str,
    cfg: Config,
    metadata_dir: str | Path,
    *,
    image_manifest: Iterable[str] | None = None,
    uncertain_policy: str | None = None,
    min_manifest_match_rate: float = 0.95,
) -> CohortBuildResult:
    """Attach metadata and labels to the images held for one site.

    Parameters
    ----------
    site
        Configured site key; ``"mimic-cxr"`` is the study's only site.
    cfg
        Loaded study configuration.
    metadata_dir
        Directory holding that site's metadata files.
    image_manifest
        Identifiers of the images actually held (filenames, paths, or bare IDs -
        matched canonically). When omitted the cohort is defined by the metadata
        instead, which is reported as a warning because the analysis population
        should be defined by the images on disk.
    uncertain_policy
        ``"nan"`` (primary) or ``"u_zeros"`` (sensitivity). Defaults to config.
    min_manifest_match_rate
        Build fails below this fraction of manifest images matching a metadata row.
        A low rate almost always means the identifier representations differ, not
        that metadata are absent - failing loudly prevents a silently truncated
        cohort.

    Returns
    -------
    CohortBuildResult

    Notes
    -----
    Validation is deliberately separate: notebooks call
    :func:`pxr.data.contracts.validate_primary_cohort` next, so the contract report
    is an explicit recorded artifact.

    Examples
    --------
    >>> res = build_cohort("mimic-cxr", cfg, meta_dir,  # doctest: +SKIP
    ...                     image_manifest=names)
    >>> print(res.flow)  # doctest: +SKIP
    >>> res.exclusion_summary()  # doctest: +SKIP
    """
    policy = uncertain_policy or cfg.data["labels"]["uncertain_policy"]["primary"]
    flow = CohortFlow(site=site)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = load_site_metadata(site, cfg, metadata_dir, flow)
    build_warnings = [str(w.message) for w in caught]
    for message in build_warnings:
        warnings.warn(message, stacklevel=2)

    # Restricting to the images actually held
    if image_manifest is None:
        message = (
            f"{site}: no image_manifest supplied, so the cohort is defined by metadata "
            "rather than by the images on disk"
        )
        build_warnings.append(message)
        warnings.warn(message, stacklevel=2)
    else:
        manifest = pd.Series(sorted(set(image_manifest)), dtype="string")
        if manifest.empty:
            raise CohortBuildError(f"{site}: image_manifest is empty")
        depth = int(cfg.sites[site].get("image_key_depth", 1))
        pattern = cfg.sites[site].get("image_key_pattern")
        wanted_keys = canonical_image_key(manifest, depth, pattern)
        if pattern is not None and wanted_keys.isna().any():
            n_bad = int(wanted_keys.isna().sum())
            raise CohortBuildError(
                f"{site}: {n_bad:,} of {len(manifest):,} held image names do not match "
                f"image_key_pattern {pattern!r} (e.g. "
                f"{manifest[wanted_keys.isna()].head(2).tolist()}); the pattern and the "
                "image naming disagree"
            )
        wanted = set(wanted_keys.dropna())
        keys = canonical_image_key(df["image_id"], depth, pattern)
        df = df[keys.isin(wanted)]
        matched = set(canonical_image_key(df["image_id"], depth, pattern).dropna())
        rate = len(matched) / len(wanted)
        missing = len(wanted) - len(matched)
        flow.record_frame(
            "manifest_matched", df,
            f"{rate:.1%} of {len(wanted):,} held images matched a usable metadata row; "
            f"{missing:,} unmatched (includes any lost to the joins above)",
        )
        if rate < min_manifest_match_rate:
            raise CohortBuildError(
                f"{site}: only {rate:.1%} of the {len(wanted):,} held images matched a metadata "
                f"row (threshold {min_manifest_match_rate:.0%}). This usually means the manifest "
                "uses a different identifier representation than the metadata, not that "
                "metadata are missing."
            )

    df = _harmonise(df, cfg, site)
    observation = [cfg.harmonisation(site).get(lab, lab) for lab in cfg.observation_schema(site)]
    df = apply_uncertain_policy(df, observation, policy)

    if cfg.data["labels"].get("no_finding_policy", "derive") == "derive":
        df = _derive_no_finding(df, cfg, site)

    # Classifying every image, then splitting
    df = df.reset_index(drop=True)
    df["outcome"] = _classify(df, cfg)

    audit_cols = ["patient_id", "study_id", "image_id", "view_raw", "is_frontal",
                  "sex", "age", "outcome"]
    if "source_partition" in df.columns:
        audit_cols.append("source_partition")
    audit = df[audit_cols].copy()
    audit.insert(3, "site", pd.array([site] * len(audit), dtype="string"))

    counts = df["outcome"].value_counts()
    for outcome in ("lateral", "view_missing", "view_nonstandard", "demographics_missing"):
        if counts.get(outcome, 0):
            flow.record(
                f"excluded_{outcome}",
                int(counts[outcome]),
                0,
                {
                    "lateral": "lateral films - excluded by study design",
                    "view_missing": "frontal but no recorded projection - data quality",
                    "view_nonstandard": "projection code outside {AP, PA}",
                    "demographics_missing": "no usable age or sex",
                }[outcome],
                kind="exclusion",
            )

    cohort = df[df["outcome"] == "retained"].drop(columns=["outcome", "is_frontal"]).copy()
    cohort = cohort.rename(columns={"view_raw": "view"})
    flow.record_frame("retained", cohort, "frontal AP/PA with usable demographics")

    # Enforcing one image per patient; selection happens upstream
    dup = cohort["patient_id"][cohort["patient_id"].duplicated(keep=False)]
    if len(dup):
        raise CohortBuildError(
            f"{site}: {dup.nunique():,} patients contribute more than one retained image "
            f"(e.g. {sorted(dup.unique())[:3]}). The held images are expected to be one per "
            "patient; this build does not select between them, so investigate the image set."
        )

    cohort = _assign_age_bin(cohort, cfg)

    keep = ["patient_id", "study_id", "image_id", "view", "sex", "age", "age_bin"]
    label_cols = [lab for lab in observation if lab in cohort.columns]
    extra = ["source_partition"] if "source_partition" in cohort.columns else []
    cohort = cohort[keep + extra + label_cols].copy()
    cohort.insert(3, "site", pd.array([site] * len(cohort), dtype="string"))
    cohort["config_hash"] = pd.array([cfg.cohort_hash] * len(cohort), dtype="string")

    for col in ("patient_id", "study_id", "image_id", "view", "sex"):
        cohort[col] = cohort[col].astype("string")
    cohort["age"] = cohort["age"].astype(float)

    flow.record_frame("final", cohort, f"{len(label_cols)} label columns retained")
    return CohortBuildResult(
        cohort=cohort.reset_index(drop=True),
        flow=flow,
        audit=audit.reset_index(drop=True),
        warnings=build_warnings,
    )


REPORTING_AGE_BANDS: tuple[int, ...] = (18, 40, 60, 80, 121)
REPORTING_AGE_LABELS: tuple[str, ...] = ("18-39", "40-59", "60-79", "80+")


def cohort_by_view(
    cohort: pd.DataFrame,
    labels: Iterable[str],
    *,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    bands: tuple[int, ...] = REPORTING_AGE_BANDS,
    band_labels: tuple[str, ...] = REPORTING_AGE_LABELS,
) -> dict[str, pd.DataFrame]:
    """Cohort characteristics by acquisition view, for the descriptive table.

    Reads the built cohort and changes nothing. Age bands match the standardisation
    bands; ages outside them are counted as ``unbanded``. Label counts use the
    labels as saved, after the uncertain policy.

    Returns
    -------
    dict
        ``summary`` (one row per view and ``all``), ``joint`` (age band x sex x view
        counts and within-view shares) and ``checks`` (uniqueness and missingness).
    """
    labels = list(labels)
    frame = cohort.copy()
    banded = pd.cut(frame["age"], list(bands), right=False, labels=list(band_labels))
    frame["age_band"] = banded.astype("string").fillna("unbanded")
    groups = [(level, frame[frame[view_col] == level]) for level in levels]
    groups.append(("all", frame[frame[view_col].isin(levels)]))

    rows = []
    for name, part in groups:
        age = part["age"]
        row = {
            "view": name, "n_patients": int(part["patient_id"].nunique()),
            "n_images": len(part), "age_mean": age.mean(), "age_sd": age.std(),
            "age_median": age.median(), "age_q1": age.quantile(0.25),
            "age_q3": age.quantile(0.75), "age_missing": int(age.isna().sum()),
            "female_share": float((part["sex"] == "Female").mean()) if len(part) else np.nan,
            "sex_missing": int(part["sex"].isna().sum()),
            "unbanded_age": int((part["age_band"] == "unbanded").sum()),
        }
        for label in labels:
            values = part[label] if label in part.columns else pd.Series(dtype=float)
            row[f"{label}_positive"] = int((values == 1).sum())
            row[f"{label}_eligible"] = int(values.notna().sum())
        rows.append(row)

    in_levels = frame[frame[view_col].isin(levels)]
    joint = (in_levels.groupby(["age_band", "sex", view_col], dropna=False, observed=True)
             .size().rename("n").reset_index())
    joint["share_within_view"] = joint["n"] / joint.groupby(view_col)["n"].transform("sum")
    checks = pd.DataFrame([{
        "rows": len(frame),
        "duplicated_patient_id": int(frame["patient_id"].duplicated().sum()),
        "duplicated_image_id": int(frame["image_id"].duplicated().sum())
        if "image_id" in frame.columns else np.nan,
        "views_outside_levels": int((~frame[view_col].isin(levels)).sum()),
        "missing_age": int(frame["age"].isna().sum()),
        "missing_sex": int(frame["sex"].isna().sum()),
    }])
    return {"summary": pd.DataFrame(rows), "joint": joint, "checks": checks}


def label_status_by_view(
    cohort: pd.DataFrame,
    raw_labels: pd.DataFrame,
    labels: Iterable[str],
    *,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    policy: str = "nan",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Original label statuses by view, recovered from the raw MIMIC-CXR label file.

    The saved cohort has already resolved uncertain labels, so it cannot tell an
    uncertain mention from no mention. This joins the raw file on the cohort's
    ``study_id`` (``subject/study``) and counts each status. Reporting only: the
    cohort is not modified. ``checks`` records join cardinality, unmatched studies
    and whether applying ``policy`` to the raw labels reproduces the cohort's.

    Raises
    ------
    CohortBuildError
        If the raw file repeats a study or lacks a column, so no join is defined.
    """
    labels = list(labels)
    _require_columns(raw_labels, ["subject_id", "study_id", *labels], "mimic-cxr",
                     "raw label file")
    raw = raw_labels[["subject_id", "study_id", *labels]].copy()
    raw["study_key"] = (pd.to_numeric(raw["subject_id"]).astype("Int64").astype(str) + "/"
                        + pd.to_numeric(raw["study_id"]).astype("Int64").astype(str))
    repeated = int(raw["study_key"].duplicated().sum())
    if repeated:
        raise CohortBuildError(f"raw label file repeats {repeated} study key(s)")
    raw = raw.drop(columns=["subject_id", "study_id"]).set_index("study_key")
    raw = raw.apply(pd.to_numeric, errors="coerce")

    key = cohort["study_id"].astype(str)
    joined = raw.reindex(key.to_numpy())
    matched = joined.index.isin(raw.index)
    resolved = apply_uncertain_policy(joined.reset_index(drop=True), labels, policy)

    rows, check = [], {
        "cohort_rows": len(cohort), "joined_rows": len(joined),
        "cohort_size_preserved": len(joined) == len(cohort),
        "duplicated_cohort_study_id": int(key.duplicated().sum()),
        "unmatched_studies": int((~matched).sum()), "raw_studies": len(raw),
        "policy": policy,
    }
    views = cohort[view_col].to_numpy()
    for label in labels:
        values = joined[label].to_numpy(dtype=float)
        if label in cohort.columns:
            saved = cohort[label].to_numpy(dtype=float)
            recovered = resolved[label].to_numpy(dtype=float)
            same = (saved == recovered) | (np.isnan(saved) & np.isnan(recovered))
            check[f"{label}_mismatches"] = int((~same[matched]).sum())
        for level in levels:
            in_view = views == level
            v, m = values[in_view], matched[in_view]
            counts = {
                "positive": int((v == 1).sum()), "negative": int((v == 0).sum()),
                "uncertain": int((v == -1).sum()),
                "unmentioned": int((np.isnan(v) & m).sum()), "unmatched": int((~m).sum()),
            }
            other = int(m.sum()) - sum(counts[k] for k in
                                       ("positive", "negative", "uncertain", "unmentioned"))
            eligible = counts["positive"] + counts["negative"]
            total = int(in_view.sum())
            rows.append({
                "label": label, "view": level, "n": total, **counts, "other_values": other,
                "eligible": eligible,
                "eligible_share": eligible / total if total else np.nan,
                "uncertain_share": counts["uncertain"] / total if total else np.nan,
                "unmentioned_share": counts["unmentioned"] / total if total else np.nan,
                "positive_share_of_eligible": counts["positive"] / eligible
                if eligible else np.nan,
            })
    checks = pd.DataFrame([check])
    checks["consistent_with_cohort"] = bool(
        check["cohort_size_preserved"] and not check["unmatched_studies"]
        and all(check.get(f"{label}_mismatches", 0) == 0 for label in labels))
    return pd.DataFrame(rows), checks
