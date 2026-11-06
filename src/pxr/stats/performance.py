"""View-specific classification and discrimination metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "PerformanceError",
    "confusion_counts",
    "bootstrap_auroc",
    "view_metrics",
]

POPULATION = "explicitly_labelled"


class PerformanceError(ValueError):
    """Raised when a performance metric cannot be computed as specified."""


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")


def confusion_counts(truth: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    """TP, FP, TN and FN among patients with an observed label.

    Masked labels (``nan``) leave the denominator, matching the training loss and the
    false-negative rate. ``n_eligible`` is what remains.
    """
    truth = np.asarray(truth, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if truth.shape != predicted.shape:
        raise PerformanceError(f"shape mismatch: {truth.shape} and {predicted.shape}")
    observed = ~np.isnan(truth)
    y, called = truth[observed], predicted[observed]
    if np.isnan(called).any():
        raise PerformanceError("an eligible patient has no binary decision")
    return {
        "tp": int(((y == 1) & (called == 1)).sum()),
        "fp": int(((y == 0) & (called == 1)).sum()),
        "tn": int(((y == 0) & (called == 0)).sum()),
        "fn": int(((y == 1) & (called == 0)).sum()),
        "n_eligible": int(observed.sum()),
    }


def _discrimination(truth: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """AUROC and AUPRC among observed labels, or ``nan`` without both classes."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    observed = ~np.isnan(truth)
    y, p = truth[observed], scores[observed]
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def bootstrap_auroc(
    truth: np.ndarray,
    scores: np.ndarray,
    *,
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, int]:
    """Percentile patient bootstrap for AUROC.

    The cohort holds one image per patient, so resampling rows resamples patients. A
    replicate holding one class has no AUROC and is not counted.

    Returns
    -------
    (low, high, usable_replicates)
    """
    from sklearn.metrics import roc_auc_score

    observed = ~np.isnan(np.asarray(truth, dtype=float))
    y = np.asarray(truth, dtype=float)[observed]
    p = np.asarray(scores, dtype=float)[observed]
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), 0

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        order = rng.integers(0, len(y), len(y))
        if len(np.unique(y[order])) == 2:
            draws.append(roc_auc_score(y[order], p[order]))
    if len(draws) < 100:
        return float("nan"), float("nan"), len(draws)
    low, high = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return float(np.percentile(draws, low)), float(np.percentile(draws, high)), len(draws)


def _metrics_row(
    truth: np.ndarray,
    predicted: np.ndarray,
    scores: np.ndarray,
    *,
    replicates: int,
    ci: float,
    seed: int,
) -> dict:
    counts = confusion_counts(truth, predicted)
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    auroc, auprc = _discrimination(truth, scores)
    row = {
        **counts,
        "n_arm": len(truth),
        "n_masked": len(truth) - counts["n_eligible"],
        "population": POPULATION,
        "sensitivity": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "fnr": _ratio(fn, tp + fn),
        "fpr": _ratio(fp, tn + fp),
        "prevalence_labelled": _ratio(tp + fn, counts["n_eligible"]),
        "prevalence_all": _ratio(tp + fn, len(truth)),
        "auroc": auroc,
        "auprc": auprc,
    }
    if replicates:
        row["auroc_ci_low"], row["auroc_ci_high"], row["auroc_usable_replicates"] = (
            bootstrap_auroc(truth, scores, replicates=replicates, ci=ci, seed=seed))
    return row


def view_metrics(
    frame: pd.DataFrame,
    labels: list[str],
    *,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    site: str = "",
    fold_col: str | None = None,
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Classification and discrimination metrics per label and acquisition view.

    Every rate is over explicitly labelled patients, so specificity, AUROC, AUPRC and
    ``prevalence_labelled`` describe that population, whose make-up differs by view.
    ``prevalence_all`` keeps masked patients in the denominator.

    Parameters
    ----------
    fold_col
        When given, one row per fold as well as label and view. Descriptive only.
    replicates
        AUROC bootstrap replicates; zero skips the interval.
    """
    views = frame[view_col].to_numpy()
    folds = [None]
    if fold_col is not None:
        folds = sorted(np.unique(frame[fold_col].to_numpy()).tolist())

    rows = []
    for label in labels:
        truth = frame[f"{label}_true"].to_numpy(dtype=float)
        predicted = frame[f"{label}_predicted"].to_numpy(dtype=float)
        scores = frame[f"{label}_score"].to_numpy(dtype=float)
        for fold in folds:
            in_fold = (np.ones(len(views), dtype=bool) if fold is None
                       else frame[fold_col].to_numpy() == fold)
            for view in levels:
                mask = in_fold & (views == view)
                row = {"site": site, "label": label, "view": view}
                if fold is not None:
                    row["fold"] = fold
                rows.append({**row, **_metrics_row(
                    truth[mask], predicted[mask], scores[mask],
                    replicates=replicates, ci=ci, seed=seed)})
    return pd.DataFrame(rows)
