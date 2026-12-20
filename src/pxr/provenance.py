"""Artifact integrity: manifests, overwrite guards and partition checks."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from fnmatch import fnmatch
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "ProvenanceError",
    "file_manifest",
    "refuse_overwrite",
    "quarantine",
    "clear_partial_run",
    "saved_run_state",
    "verify_new_outputs",
    "atomic_write",
    "replace_derived",
    "verify_held_out_rows",
    "verify_score_partition",
    "decision_flips",
    "require_tested",
    "compare_estimates",
    "run_environment",
    "settings_fingerprint",
    "git_commit",
    "reproducibility_manifest",
]

RECORDED_PACKAGES: tuple[str, ...] = (
    "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "statsmodels", "torch", "torchvision",
)


REPLACEABLE_OUTPUTS: tuple[str, ...] = ("decisions_*.parquet", "calibration_*.csv")


class ProvenanceError(RuntimeError):
    """Raised when a step would endanger an original artifact."""


def run_environment(
    *, packages: Iterable[str] = RECORDED_PACKAGES, **settings: object
) -> pd.DataFrame:
    """Python, platform and package versions of this run, plus any named settings."""
    record = {"python": platform.python_version(), "platform": platform.platform()}
    for package in packages:
        try:
            record[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            record[package] = "not installed"
    record.update({name: str(value) for name, value in settings.items()})
    return pd.DataFrame({"item": list(record), "value": list(record.values())})


def settings_fingerprint(settings: Mapping[str, object], length: int = 12) -> str:
    """SHA-256 of the canonical JSON of ``settings``, as the config hashes are computed.

    Fingerprints settings that sit outside every scoped hash, such as the post hoc
    block, so a change to them is recorded without moving ``analysis_hash``.
    """
    canonical = json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


def git_commit(repo: str | Path = ".") -> dict[str, object]:
    """HEAD commit of ``repo`` and whether tracked files differ from it.

    Returns ``"unavailable"`` rather than raising where git or the repository is
    absent, so a manifest records the gap instead of failing.
    """
    def run(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                              text=True, check=True, timeout=30).stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
        dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unavailable", "tracked_changes": "unknown"}
    return {"commit": commit, "tracked_changes": dirty}


def reproducibility_manifest(
    *,
    hashes: Mapping[str, str],
    source_hashes: Mapping[str, object],
    supplementary_settings: Mapping[str, object],
    seeds: Mapping[str, object],
    statistical_parameters: Mapping[str, object],
    inputs: pd.DataFrame,
    outputs: pd.DataFrame,
    output_status: Mapping[str, str],
    environment: pd.DataFrame,
    repo: str | Path = ".",
    split_fingerprints: Mapping[str, str] | None = None,
) -> dict:
    """Everything needed to say which code, settings and artifacts produced the outputs.

    ``inputs`` and ``outputs`` are :func:`file_manifest` tables, so every file
    carries its SHA-256. ``output_status`` names each output's state, such as
    ``executed`` or ``implemented, not executed on study data``. The result is plain
    JSON-serialisable data; writing it is left to the caller.

    Raises
    ------
    ProvenanceError
        If a listed input is missing, since a manifest must not describe an
        artifact that was not there.
    """
    missing = inputs.loc[inputs["status"] != "found", "pattern"].tolist() \
        if len(inputs) else []
    if missing:
        raise ProvenanceError(f"manifest inputs not found: {missing}")

    def records(table: pd.DataFrame) -> list[dict]:
        return json.loads(table.to_json(orient="records")) if len(table) else []

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repository": git_commit(repo),
        "hashes": dict(hashes),
        "source_hashes": dict(source_hashes),
        "split_fingerprints": dict(split_fingerprints or {}),
        "supplementary_settings": dict(supplementary_settings),
        "supplementary_settings_fingerprint": settings_fingerprint(supplementary_settings),
        "seeds": dict(seeds),
        "statistical_parameters": dict(statistical_parameters),
        "environment": dict(zip(environment["item"], environment["value"], strict=True)),
        "inputs": records(inputs),
        "outputs": records(outputs),
        "output_status": dict(output_status),
    }


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def file_manifest(root: str | Path, patterns: Iterable[str]) -> pd.DataFrame:
    """Path, size and SHA-256 of every file under ``root`` matching a pattern.

    A pattern that matches nothing still gets a row, so an absence is recorded
    rather than left for a reader to infer.
    """
    root = Path(root)
    rows = []
    for pattern in patterns:
        found = sorted(p for p in root.rglob(pattern) if p.is_file())
        if not found:
            rows.append({"pattern": pattern, "path": "", "bytes": 0, "sha256": "",
                         "status": "not found"})
        for path in found:
            rows.append({"pattern": pattern, "path": path.relative_to(root).as_posix(),
                         "bytes": path.stat().st_size, "sha256": _sha256(path),
                         "status": "found"})
    return pd.DataFrame(rows)


def refuse_overwrite(paths: Iterable[str | Path]) -> None:
    """Raise if any path already exists, naming all of them, before anything is written."""
    existing = [str(path) for path in paths if Path(path).exists()]
    if existing:
        raise ProvenanceError(
            f"refusing to overwrite {len(existing)} existing artifact(s): {existing}. "
            "Originals are never replaced."
        )


def quarantine(path: str | Path, directory: str | Path) -> Path:
    """Move a file aside under a timestamped name, so nothing is deleted or replaced."""
    path, directory = Path(path), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = directory / f"{path.stem}.{stamp}{path.suffix}"
    refuse_overwrite([target])
    path.rename(target)
    return target


def clear_partial_run(
    paths: Iterable[str | Path],
    directory: str | Path,
    *,
    recover: bool = False,
) -> list[Path]:
    """Refuse to replace a finished run, and quarantine an unfinished one on request.

    Some outputs present and others absent means an earlier run died while writing.
    A complete set is always refused, whatever ``recover`` says.

    Returns
    -------
    list of Path
        Where any partial outputs were moved.
    """
    paths = [Path(path) for path in paths]
    existing = [path for path in paths if path.exists()]
    if not existing:
        return []
    if len(existing) == len(paths):
        refuse_overwrite(existing)
    if not recover:
        raise ProvenanceError(
            f"{len(existing)} of {len(paths)} outputs exist, so an earlier run stopped "
            f"while writing: {[str(path) for path in existing]}. Check whether anything "
            f"relies on them, then set recover=True to move them to {directory}."
        )
    return [quarantine(path, directory) for path in existing]


def _saved_decisions_differ(
    saved: pd.DataFrame,
    fresh: pd.DataFrame,
    *,
    folds: pd.DataFrame,
    split: str,
    membership: Mapping[int, str],
    labels: list[str],
    tolerance: float,
) -> list[str]:
    """Ways whole saved decisions disagree with the partition or the fresh run."""
    needed = {"patient_id", "fold", "split_fingerprint", "membership_fingerprint"}
    for label in labels:
        needed |= {f"{label}_true", f"{label}_calibrated", f"{label}_predicted"}
    if needed - set(saved.columns):
        return [f"decisions lack {sorted(needed - set(saved.columns))[:4]}"]

    problems = []
    if set(saved["split_fingerprint"]) != {split}:
        problems.append(f"decisions carry split {sorted(set(saved['split_fingerprint']))}")
    if not (saved["membership_fingerprint"] == saved["fold"].map(dict(membership))).all():
        problems.append("decisions carry the wrong membership for their fold")
    try:
        verify_held_out_rows(saved, folds)
        flips = decision_flips(saved, fresh, labels)
    except ProvenanceError as exc:
        return [*problems, str(exc)]
    if flips["flips"].sum():
        changed = flips[flips["flips"] > 0]
        problems.append(f"{int(flips['flips'].sum())} decision(s) differ: "
                        f"{dict(zip(changed['label'], changed['flips'], strict=True))}")

    before, after = saved.sort_values("patient_id"), fresh.sort_values("patient_id")
    for label in labels:
        if not np.array_equal(before[f"{label}_true"].to_numpy(float),
                              after[f"{label}_true"].to_numpy(float), equal_nan=True):
            problems.append(f"{label}: ground truth differs")
        if not np.allclose(before[f"{label}_calibrated"].to_numpy(float),
                           after[f"{label}_calibrated"].to_numpy(float),
                           rtol=0, atol=tolerance, equal_nan=True):
            problems.append(f"{label}: calibrated scores differ by more than {tolerance}")
    return problems


def _saved_calibration_differs(
    saved: pd.DataFrame, fresh: pd.DataFrame, *, tolerance: float
) -> list[str]:
    """Ways a whole saved calibration disagrees with the fresh run."""
    keys = ["fold", "arm", "label"]
    values = ["threshold", *[c for c in fresh.columns if c.startswith("T_")]]
    if set(keys + values) - set(saved.columns):
        return [f"calibration lacks {sorted(set(keys + values) - set(saved.columns))}"]
    before, after = saved.sort_values(keys), fresh.sort_values(keys)
    if before[keys].to_numpy().tolist() != after[keys].to_numpy().tolist():
        return ["calibration holds different folds, arms or labels"]
    return [f"calibration {column} differs by more than {tolerance}" for column in values
            if not np.allclose(before[column].to_numpy(float), after[column].to_numpy(float),
                               rtol=0, atol=tolerance, equal_nan=True)]


def saved_run_state(
    decisions_path: str | Path,
    calibration_path: str | Path,
    decisions: pd.DataFrame,
    calibration: pd.DataFrame,
    *,
    folds: pd.DataFrame,
    split: str,
    membership: Mapping[int, str],
    labels: list[str],
    tolerance: float = 1e-6,
) -> tuple[str, list[str]]:
    """Compare saved outputs with the run just computed, without changing either.

    Files existing does not show they finished, since a crash during the last write
    leaves every name in place. Binary decisions must match exactly; ``tolerance``
    covers floating-point noise in calibrated scores, temperatures and thresholds.

    Returns
    -------
    (state, problems)
        ``valid`` matches. ``damaged`` is unreadable or short, as an interrupted write
        leaves it. ``different`` is whole but disagrees, which a rerun must not settle.
    """
    try:
        saved_decisions = pd.read_parquet(decisions_path)
        saved_calibration = pd.read_csv(calibration_path)
    except (OSError, ValueError) as exc:
        return "damaged", [f"unreadable: {exc}"]

    short = [f"{name} hold {len(saved):,} of {len(fresh):,} rows"
             for name, saved, fresh in (("decisions", saved_decisions, decisions),
                                        ("calibration", saved_calibration, calibration))
             if len(saved) < len(fresh)]
    if short:
        return "damaged", short

    problems = [
        *_saved_decisions_differ(saved_decisions, decisions, folds=folds, split=split,
                                 membership=membership, labels=labels, tolerance=tolerance),
        *_saved_calibration_differs(saved_calibration, calibration, tolerance=tolerance),
    ]
    return ("different", problems) if problems else ("valid", [])


def verify_new_outputs(
    decisions: pd.DataFrame,
    calibration: pd.DataFrame,
    *,
    folds: pd.DataFrame,
    split: str,
    membership: Mapping[int, str],
    labels: list[str],
) -> None:
    """Refuse fresh outputs that could not stand in for the files they would replace."""
    problems = _saved_decisions_differ(decisions, decisions, folds=folds, split=split,
                                       membership=membership, labels=labels, tolerance=0.0)
    grid = {(fold, label) for fold in folds["fold"].unique() for label in labels}
    if len(calibration) != len(grid) or set(
            zip(calibration["fold"], calibration["label"], strict=True)) != grid:
        problems.append("calibration does not hold one row per fold and label")
    if problems:
        raise ProvenanceError(f"new outputs failed their checks: {problems}")


def _staging_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.writing")


def atomic_write(path: str | Path, write: Callable[[Path], object]) -> None:
    """Write through a sibling file, so ``path`` is only ever absent or whole."""
    path = Path(path)
    staging = _staging_path(path)
    try:
        write(staging)
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def replace_derived(
    writers: Mapping[str | Path, Callable[[Path], object]],
    directory: str | Path,
    *,
    reason: str,
) -> Path:
    """Replace approved derived outputs, keeping every previous version.

    Each new file is staged and each old file copied and verified before the first
    replacement, so a failure leaves the originals active or archived. The archive's
    ``replacement_log.csv`` is written first and records both digests for each file.

    Returns
    -------
    Path
        The timestamped folder holding the previous versions and the log.
    """
    targets = {Path(path): write for path, write in writers.items()}
    refused = [path.name for path in targets
               if not any(fnmatch(path.name, pattern) for pattern in REPLACEABLE_OUTPUTS)]
    if refused:
        raise ProvenanceError(f"not an approved derived output, so not replaced: {refused}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = Path(directory) / stamp
    try:
        for path, write in targets.items():
            write(_staging_path(path))

        archive.mkdir(parents=True)
        rows = []
        for path in targets:
            previous = ""
            if path.exists():
                shutil.copy2(path, archive / path.name)
                previous = _sha256(path)
                if _sha256(archive / path.name) != previous:
                    raise ProvenanceError(f"the backup of {path.name} does not match it")
            rows.append({"replaced_utc": stamp, "file": path.name, "reason": reason,
                         "previous_sha256": previous,
                         "new_sha256": _sha256(_staging_path(path))})
        pd.DataFrame(rows).to_csv(archive / "replacement_log.csv", index=False)

        for path in targets:
            os.replace(_staging_path(path), path)
    finally:
        for path in targets:
            _staging_path(path).unlink(missing_ok=True)
    return archive


def verify_held_out_rows(
    scored: pd.DataFrame,
    folds: pd.DataFrame,
    *,
    id_col: str = "patient_id",
    fold_col: str = "fold",
) -> None:
    """Refuse held-out rows unless every patient appears once, in their recorded fold."""
    for name, frame in (("held-out rows", scored), ("the fold table", folds)):
        repeated = frame[id_col][frame[id_col].duplicated()]
        if len(repeated):
            raise ProvenanceError(
                f"{name}: {repeated.nunique()} patient(s) appear more than once "
                f"(e.g. {repeated.unique()[:3].tolist()})"
            )
    merged = scored[[id_col, fold_col]].merge(
        folds[[id_col, fold_col]], on=id_col, how="outer",
        suffixes=("_scored", "_recorded"), indicator=True)
    if not (merged["_merge"] == "both").all():
        raise ProvenanceError("held-out rows do not cover the recorded folds exactly")
    if not (merged[f"{fold_col}_scored"] == merged[f"{fold_col}_recorded"]).all():
        raise ProvenanceError("some held-out rows carry a fold the partition disagrees with")


def verify_score_partition(
    oof: pd.DataFrame,
    validation: pd.DataFrame,
    folds: pd.DataFrame,
    *,
    split: str,
    membership: Mapping[int, str],
    id_col: str = "patient_id",
    fold_col: str = "fold",
) -> None:
    """Refuse scores that do not belong to the recorded partition.

    Out-of-fold scores carry no stamp, so each patient's fold is compared with
    ``folds``. Validation scores must carry ``split`` and their fold's ``membership``,
    and a patient may recur across folds but not within one.
    """
    verify_held_out_rows(oof, folds, id_col=id_col, fold_col=fold_col)

    stamps = {"split_fingerprint", "membership_fingerprint"}
    if not stamps <= set(validation.columns):
        raise ProvenanceError(f"validation scores lack {sorted(stamps - set(validation.columns))}")
    if set(validation["split_fingerprint"]) != {split}:
        raise ProvenanceError(
            f"validation scores carry split {sorted(set(validation['split_fingerprint']))}, "
            f"but the partition is {split}"
        )
    expected = validation[fold_col].map(dict(membership))
    if not (validation["membership_fingerprint"] == expected).all():
        raise ProvenanceError("validation scores carry the wrong membership for their fold")
    if validation.duplicated([id_col, fold_col]).any():
        raise ProvenanceError("a patient appears twice in one fold's validation scores")


def decision_flips(
    saved: pd.DataFrame,
    rebuilt: pd.DataFrame,
    labels: list[str],
    *,
    id_col: str = "patient_id",
) -> pd.DataFrame:
    """Patients whose binary decision differs between two runs, per label."""
    before = saved.sort_values(id_col)
    after = rebuilt.sort_values(id_col)
    if before[id_col].tolist() != after[id_col].tolist():
        raise ProvenanceError("the two decision sets do not hold the same patients")
    rows = []
    for label in labels:
        old = before[f"{label}_predicted"].to_numpy()
        new = after[f"{label}_predicted"].to_numpy()
        rows.append({"label": label, "n": len(old), "flips": int((old != new).sum())})
    return pd.DataFrame(rows)


def require_tested(gaps: pd.DataFrame, labels: Iterable[str]) -> None:
    """Refuse a family holding a label with no p-value, which Holm would silently drop."""
    tested = set(gaps.loc[gaps["p_value"].notna(), "label"])
    untested = sorted(set(labels) - tested)
    if untested:
        raise ProvenanceError(
            f"no p-value for {untested}. Notebook 07 tests only the primary and exploratory "
            "tiers, so this family cannot be corrected as named; resolve it first."
        )


def compare_estimates(
    original: pd.DataFrame,
    updated: pd.DataFrame,
    keys: list[str],
    columns: list[str],
    *,
    tolerance: float = 0.0,
) -> pd.DataFrame:
    """Original and updated values side by side, one row per key and column.

    ``match`` is false where the values differ by more than ``tolerance``, or where a
    row exists on one side only. Two missing values count as a match, but a column
    neither table holds is refused: nothing was compared, so nothing can match.
    """
    absent = [c for c in columns if c not in original.columns and c not in updated.columns]
    if absent:
        raise ProvenanceError(f"neither table holds column(s) {absent}; nothing to compare")

    def index(frame: pd.DataFrame) -> dict:
        records = frame.to_dict("records")
        table = {tuple(row[key] for key in keys): row for row in records}
        if len(table) != len(records):
            raise ProvenanceError(f"keys {keys} do not identify rows uniquely")
        return table

    before, after = index(original), index(updated)
    rows = []
    for key in sorted(set(before) | set(after), key=str):
        for column in columns:
            old = before.get(key, {}).get(column, float("nan"))
            new = after.get(key, {}).get(column, float("nan"))
            both_missing = pd.isna(old) and pd.isna(new)
            if both_missing and key in before and key in after:
                match, difference = True, 0.0
            elif pd.isna(old) or pd.isna(new):
                match, difference = False, float("nan")
            elif isinstance(old, str) or isinstance(new, str):
                match, difference = old == new, float("nan")
            else:
                difference = float(new) - float(old)
                match = abs(difference) <= tolerance
            rows.append({**dict(zip(keys, key, strict=True)), "column": column,
                         "original": old, "updated": new, "difference": difference,
                         "match": bool(match)})
    return pd.DataFrame(rows)
