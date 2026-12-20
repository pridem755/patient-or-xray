"""View-specific classification and discrimination metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "PerformanceError",
    "confusion_counts",
    "bootstrap_auroc",
    "bootstrap_auprc",
    "wilson_interval",
    "view_metrics",
    "view_contrasts",
]

POPULATION = "explicitly_labelled"

RATE_CI_METHOD = "wilson"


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


def wilson_interval(successes: int, total: int, ci: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion, or ``nan`` when ``total`` is zero."""
    from scipy.stats import norm

    if total <= 0:
        return float("nan"), float("nan")
    z = float(norm.ppf(0.5 + ci / 2))
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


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


def bootstrap_auprc(
    truth: np.ndarray,
    scores: np.ndarray,
    *,
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, int]:
    """Percentile patient bootstrap for AUPRC, mirroring :func:`bootstrap_auroc`.

    Uses its own generator, so adding it leaves the AUROC interval unchanged.
    """
    from sklearn.metrics import average_precision_score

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
            draws.append(average_precision_score(y[order], p[order]))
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
    row.update({
        "n_positive": tp + fn, "n_negative": tn + fp,
        "ppv": _ratio(tp, tp + fp), "npv": _ratio(tn, tn + fn),
    })
    for name, k, n in (("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp),
                       ("fnr", fn, tp + fn), ("fpr", fp, tn + fp),
                       ("ppv", tp, tp + fp), ("npv", tn, tn + fn)):
        row[f"{name}_ci_low"], row[f"{name}_ci_high"] = wilson_interval(k, n, ci)
    row["rate_ci_method"] = RATE_CI_METHOD
    if replicates:
        row["auprc_ci_low"], row["auprc_ci_high"], row["auprc_usable_replicates"] = (
            bootstrap_auprc(truth, scores, replicates=replicates, ci=ci, seed=seed))
    undefined = []
    if tp + fn == 0:
        undefined.append("no eligible positives: sensitivity, FNR, AUROC, AUPRC undefined")
    if tn + fp == 0:
        undefined.append("no eligible negatives: specificity, FPR, AUROC undefined")
    if tp + fp == 0:
        undefined.append("no positive calls: PPV undefined")
    if tn + fn == 0:
        undefined.append("no negative calls: NPV undefined")
    row["undefined"] = "; ".join(undefined)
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
    score_suffix: str = "score",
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
        AUROC and AUPRC bootstrap replicates; zero skips both intervals. Rate
        intervals are Wilson and always given.
    score_suffix
        Scores read for AUROC and AUPRC, ``{label}_{score_suffix}``: ``score`` is the
        uncalibrated model output, recorded in ``score_source``.
    """
    views = frame[view_col].to_numpy()
    folds = [None]
    if fold_col is not None:
        folds = sorted(np.unique(frame[fold_col].to_numpy()).tolist())

    rows = []
    for label in labels:
        truth = frame[f"{label}_true"].to_numpy(dtype=float)
        predicted = frame[f"{label}_predicted"].to_numpy(dtype=float)
        scores = frame[f"{label}_{score_suffix}"].to_numpy(dtype=float)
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
                    replicates=replicates, ci=ci, seed=seed),
                    "score_source": score_suffix,
                    "aggregation": "pooled out-of-fold" if fold is None else "single fold"})
    return pd.DataFrame(rows)


def _auroc(y: np.ndarray, p: np.ndarray) -> float:
    """AUROC by the Mann-Whitney rank sum, ties at mid-rank, as scikit-learn computes it."""
    from scipy.stats import rankdata

    positives = y == 1
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(p)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _auprc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    if not (y == 1).any() or (y == 1).all():
        return float("nan")
    return float(average_precision_score(y, p))


def _fpr(y: np.ndarray, called: np.ndarray) -> float:
    negatives = y == 0
    return float(called[negatives].mean()) if negatives.any() else float("nan")


def view_contrasts(
    frame: pd.DataFrame,
    labels: list[str],
    *,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    site: str = "",
    metrics: tuple[str, ...] = ("auroc", "auprc", "fpr"),
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
    score_suffix: str = "score",
) -> pd.DataFrame:
    """AP-PA differences in AUROC, AUPRC and FPR, with stratified bootstrap intervals.

    Secondary analyses that put the primary FNR gap in context; no p-values are
    given. Differences are ``levels[1] - levels[0]`` (AP minus PA), the primary
    convention. AP and PA patients are disjoint, so each replicate resamples within
    each view separately and never pairs patients across views. All metrics use
    explicitly labelled patients only; AUPRC depends on prevalence, which is
    reported per view beside it.

    Returns
    -------
    DataFrame
        One row per label and metric: per-view values, the difference, its
        percentile interval, usable replicates and per-view denominators.
    """
    known = {"auroc", "auprc", "fpr"}
    if not set(metrics) <= known:
        raise PerformanceError(f"unknown metric(s) {sorted(set(metrics) - known)}")
    views = frame[view_col].to_numpy()
    rows = []
    for label in labels:
        truth = frame[f"{label}_true"].to_numpy(dtype=float)
        scores = frame[f"{label}_{score_suffix}"].to_numpy(dtype=float)
        called = frame[f"{label}_predicted"].to_numpy(dtype=float)
        arms = {}
        for level in levels:
            mask = (views == level) & ~np.isnan(truth)
            y, p, c = truth[mask], scores[mask], called[mask]
            if np.isnan(c).any():
                raise PerformanceError(f"{label} {level}: an eligible patient has no decision")
            arms[level] = (y, p, c)

        def value(metric: str, y: np.ndarray, p: np.ndarray, c: np.ndarray) -> float:
            """One view's metric from its labels, scores and binary calls."""
            if metric == "auroc":
                return _auroc(y, p)
            if metric == "auprc":
                return _auprc(y, p)
            return _fpr(y, c)

        rng = np.random.default_rng(seed)
        draws = {metric: [] for metric in metrics}
        for _ in range(replicates):
            resampled = {}
            for level in levels:
                y, p, c = arms[level]
                order = rng.integers(0, len(y), len(y)) if len(y) else np.array([], int)
                resampled[level] = (y[order], p[order], c[order])
            for metric in metrics:
                diff = (value(metric, *resampled[levels[1]])
                        - value(metric, *resampled[levels[0]]))
                if not np.isnan(diff):
                    draws[metric].append(diff)

        for metric in metrics:
            a, b = (value(metric, *arms[level]) for level in levels)
            usable = len(draws[metric])
            low = high = float("nan")
            if usable >= 100:
                low, high = (float(np.percentile(draws[metric], q))
                             for q in ((1 - ci) / 2 * 100, (1 + ci) / 2 * 100))
            row = {"site": site, "label": label, "metric": metric,
                   f"{metric}_{levels[0]}": a, f"{metric}_{levels[1]}": b,
                   "difference": b - a, "ci_low": low, "ci_high": high,
                   "usable_replicates": usable, "attempted_replicates": replicates,
                   "ci_level": ci, "ci_method": "view-stratified percentile bootstrap",
                   "bootstrap_seed": seed, "score_source": score_suffix,
                   "aggregation": "pooled out-of-fold", "population": POPULATION,
                   "status": "secondary"}
            for level in levels:
                y = arms[level][0]
                row[f"n_positive_{level}"] = int((y == 1).sum())
                row[f"n_negative_{level}"] = int((y == 0).sum())
                row[f"prevalence_labelled_{level}"] = float((y == 1).mean()) if len(y) \
                    else float("nan")
            if np.isnan(a) or np.isnan(b):
                row["undefined"] = "metric undefined in at least one view"
            rows.append(row)
    return pd.DataFrame(rows)
