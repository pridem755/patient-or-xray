"""Artifact integrity: manifests, overwrite guards and partition checks."""

from __future__ import annotations

import hashlib
import platform
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd

__all__ = [
    "ProvenanceError",
    "file_manifest",
    "refuse_overwrite",
    "quarantine",
    "clear_partial_run",
    "verify_held_out_rows",
    "verify_score_partition",
    "decision_flips",
    "require_tested",
    "compare_estimates",
    "run_environment",
]

RECORDED_PACKAGES: tuple[str, ...] = (
    "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "statsmodels", "torch", "torchvision",
)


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
            f"no p-value for {untested}. Notebook 09 tests only the primary and exploratory "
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
