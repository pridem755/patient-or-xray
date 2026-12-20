"""Primary AP-PA disparity analysis, standardisation and multiplicity control."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "FairnessError",
    "GapEstimate",
    "StandardisedGap",
    "DEFAULT_REFERENCE_MIX",
    "DEFAULT_ADJUSTMENT_STRATA",
    "DEFAULT_AGE_BANDS",
    "DEFAULT_AGE_BAND_LABELS",
    "add_age_band",
    "acquisition_gap",
    "demographic_support",
    "analyse_acquisition",
    "AcquisitionAnalysis",
    "reference_distribution",
    "standardise_by_strata",
    "EQUIVALENCE_MARGIN",
    "MIN_POSITIVES_PER_CELL",
    "MAX_REWEIGHT_DISTANCE",
    "MAX_REWEIGHT_RATIO",
    "MAX_DROPPED_SHARE",
    "false_negative_rate",
    "group_gap",
    "within_view_gaps",
    "standardised_gap",
    "interaction_model",
    "holm_correct",
    "two_proportion_test",
    "benjamini_hochberg",
    "per_fold_gaps",
    "hierarchical_reading",
    "paired_arm_contrast",
    "bonferroni_intervals",
]

EQUIVALENCE_MARGIN = 0.02

MIN_POSITIVES_PER_CELL = 10

MAX_REWEIGHT_RATIO = 3.0

MAX_DROPPED_SHARE = 0.05

MAX_REWEIGHT_DISTANCE = 0.30

DEFAULT_ADJUSTMENT_STRATA: tuple[str, ...] = ("age_band", "sex")

DEFAULT_AGE_BANDS: tuple[int, ...] = (18, 40, 60, 80, 121)
DEFAULT_AGE_BAND_LABELS: tuple[str, ...] = ("18-39", "40-59", "60-79", "80+")

DEFAULT_REFERENCE_MIX: dict[str, float] = {"AP": 0.5, "PA": 0.5}

_ALPHA_TOLERANCE = 1e-12

_CI_METHOD = "percentile_patient_bootstrap"

_REFERENCE_METHOD = "pooled_disease_positive_age_sex_rebuilt_per_replicate"


class FairnessError(ValueError):
    """Raised when a fairness estimate cannot be computed as specified."""


@dataclass
class GapEstimate:
    """A difference in false-negative rate between two groups."""

    label: str
    site: str
    stratum: str
    level_a: str
    level_b: str
    rate_a: float
    rate_b: float
    gap: float
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    n_a: int = 0
    n_b: int = 0
    view: str = "both"

    @property
    def significant(self) -> bool:
        """True when the interval excludes zero."""
        if np.isnan(self.ci_low) or np.isnan(self.ci_high):
            return False
        return not (self.ci_low <= 0 <= self.ci_high)

    def as_row(self) -> dict:
        return {**vars(self), "significant": self.significant}


@dataclass
class StandardisedGap:
    """Raw and acquisition-standardised gaps, and the difference between them."""

    label: str
    site: str
    stratum: str
    gap_raw: float
    gap_standardised: float
    delta: float
    delta_ci_low: float = float("nan")
    delta_ci_high: float = float("nan")
    magnitude_change: float = float("nan")
    magnitude_ci_low: float = float("nan")
    magnitude_ci_high: float = float("nan")
    raw_ci: tuple[float, float] = (float("nan"), float("nan"))
    standardised_ci: tuple[float, float] = (float("nan"), float("nan"))
    positivity_ok: bool = True
    positivity_note: str = ""
    n_a: int = 0
    n_b: int = 0

    equivalence_margin: float = EQUIVALENCE_MARGIN
    usable_replicates: int = 0
    attempted_replicates: int = 0
    replicates_with_dropped_strata: int = 0
    ci_level: float = 0.95
    seed: int | None = None
    reference_method: str = ""

    @property
    def verdict(self) -> str:
        """Which pre-specified outcome the interval supports.

        Read from ``|Gap_standardised| - |Gap_raw|``, the change in disparity
        *magnitude*, not from the sign of ``delta``. The two agree only when the raw
        gap is positive: with a negative raw gap, standardisation that shrinks the
        disparity raises ``delta``, so a sign rule reports masking for an attenuation.

        ``demographically_robust`` requires the whole interval to lie within the
        equivalence margin, not merely to cover zero. An interval covering zero
        establishes only that a shift was not detected - compatible with a substantial
        one the study lacked power to find.

        The label says the disparity survived adjustment for measured age and sex. It
        does not say the disparity is caused by acquisition: AP imaging also marks
        severity, positioning, equipment and care setting, none of which are adjusted
        here.
        """
        if np.isnan(self.magnitude_ci_low) or np.isnan(self.magnitude_ci_high):
            return "not estimated"
        if self.magnitude_ci_high < 0:
            return "demographic_attenuation"
        if self.magnitude_ci_low > 0:
            return "demographic_masking"
        inside = (self.magnitude_ci_low >= -self.equivalence_margin
                  and self.magnitude_ci_high <= self.equivalence_margin)
        return "demographically_robust" if inside else "inconclusive"

    @property
    def magnitude_direction(self) -> str:
        """Whether the interval shows standardisation moving the gap, ignoring size."""
        if np.isnan(self.magnitude_ci_low) or np.isnan(self.magnitude_ci_high):
            return "not estimated"
        if self.magnitude_ci_high < 0:
            return "shrinks"
        if self.magnitude_ci_low > 0:
            return "widens"
        return "no_detected_change"

    @property
    def within_margin(self) -> bool:
        """True when the whole interval lies inside the equivalence margin.

        Reported beside ``verdict``, which it does not alter: an interval can exclude
        zero and still sit inside the margin, a real but practically negligible shift.
        """
        if np.isnan(self.magnitude_ci_low) or np.isnan(self.magnitude_ci_high):
            return False
        return bool(self.magnitude_ci_low >= -self.equivalence_margin
                    and self.magnitude_ci_high <= self.equivalence_margin)

    @property
    def magnitude_ci_excludes_zero(self) -> bool:
        """True when the magnitude-change interval lies wholly on one side of zero."""
        return self.magnitude_direction in ("shrinks", "widens")

    def as_row(self) -> dict:
        return {
            "label": self.label, "site": self.site, "stratum": self.stratum,
            "gap_raw": self.gap_raw, "raw_ci_low": self.raw_ci[0],
            "raw_ci_high": self.raw_ci[1],
            "gap_standardised": self.gap_standardised,
            "std_ci_low": self.standardised_ci[0],
            "std_ci_high": self.standardised_ci[1],
            "delta": self.delta, "delta_ci_low": self.delta_ci_low,
            "delta_ci_high": self.delta_ci_high,
            "magnitude_change": self.magnitude_change,
            "magnitude_ci_low": self.magnitude_ci_low,
            "magnitude_ci_high": self.magnitude_ci_high,
            "verdict": self.verdict,
            "magnitude_direction": self.magnitude_direction,
            "within_margin": self.within_margin,
            "positivity_ok": self.positivity_ok, "positivity_note": self.positivity_note,
            "equivalence_margin": self.equivalence_margin,
            "usable_replicates": self.usable_replicates,
            "attempted_replicates": self.attempted_replicates,
            "replicates_with_dropped_strata": self.replicates_with_dropped_strata,
            "n_a": self.n_a, "n_b": self.n_b,
            "magnitude_ci_excludes_zero": self.magnitude_ci_excludes_zero,
            "attenuation_detected": self.magnitude_direction == "shrinks",
            "amplification_detected": self.magnitude_direction == "widens",
            "discarded_replicates": self.attempted_replicates - self.usable_replicates,
            "ci_level": self.ci_level, "ci_method": _CI_METHOD,
            "reference_method": self.reference_method, "bootstrap_seed": self.seed,
        }


# --- Vectorised core ---


def _require_decisions(positives: pd.DataFrame, predicted: str) -> None:
    """Refuse a positive patient with no decision: NaN is not 0, so it reads as detected."""
    missing = int(positives[predicted].isna().sum())
    if missing:
        raise FairnessError(
            f"{missing} disease-positive patient(s) have no {predicted}; an absent "
            "decision would count as a detection and understate the false-negative rate"
        )


def _as_arrays(
    frame: pd.DataFrame, label: str, stratum: str, levels: tuple[str, str],
    view_col: str = "view",
) -> dict:
    """Reduce a frame to the four arrays the bootstrap needs.

    The bootstrap recomputes several statistics thousands of times, and doing that on
    a DataFrame spends most of its time in pandas indexing rather than arithmetic.
    Converting once to boolean and integer arrays lets each replicate be a handful of
    numpy operations on an index vector.

    Only disease-positive patients are kept: every rate here has positives as its
    denominator, so the rest never enter a calculation.
    """
    truth, predicted = f"{label}_true", f"{label}_predicted"
    if truth not in frame.columns or predicted not in frame.columns:
        raise FairnessError(f"frame lacks {truth} or {predicted}")
    if stratum not in frame.columns:
        raise FairnessError(f"frame lacks the stratum column {stratum!r}")

    positives = frame[frame[truth] == 1]
    _require_decisions(positives, predicted)
    return {
        "missed": (positives[predicted] == 0).to_numpy(),
        "is_a": (positives[stratum] == levels[0]).to_numpy(),
        "is_b": (positives[stratum] == levels[1]).to_numpy(),
        "view": positives[view_col].to_numpy(),
        "n": len(positives),
    }


def _rate(missed: np.ndarray, mask: np.ndarray) -> float:
    """False-negative rate within a mask, or ``nan`` where the mask is empty."""
    total = mask.sum()
    return float(missed[mask].sum() / total) if total else float("nan")


def _gaps_from_arrays(
    arrays: dict, order: np.ndarray | None, reference: dict[str, float],
) -> tuple[float, float]:
    """Raw and standardised gaps for one (possibly resampled) ordering.

    Both are computed from the same rows, which is what makes the paired bootstrap
    paired: their correlation is carried into the interval on their difference.
    """
    missed = arrays["missed"] if order is None else arrays["missed"][order]
    is_a = arrays["is_a"] if order is None else arrays["is_a"][order]
    is_b = arrays["is_b"] if order is None else arrays["is_b"][order]
    view = arrays["view"] if order is None else arrays["view"][order]

    raw = _rate(missed, is_b) - _rate(missed, is_a)

    standardised = 0.0
    for group, sign in ((is_b, 1.0), (is_a, -1.0)):
        total = 0.0
        for name, weight in reference.items():
            rate = _rate(missed, group & (view == name))
            if np.isnan(rate):
                return raw, float("nan")
            total += weight * rate
        standardised += sign * total
    return raw, standardised


# --- Rates and gaps ---


def false_negative_rate(frame: pd.DataFrame, label: str) -> float:
    """Share of truly positive patients the model called negative.

    Computed among positives only - the denominator is patients who have the
    disease, which is what makes this a *missed diagnosis* rate rather than an
    error rate.
    """
    truth, predicted = f"{label}_true", f"{label}_predicted"
    if truth not in frame.columns or predicted not in frame.columns:
        raise FairnessError(f"frame lacks {truth} or {predicted}")
    positives = frame[frame[truth] == 1]
    if len(positives) == 0:
        return float("nan")
    _require_decisions(positives, predicted)
    return float((positives[predicted] == 0).mean())


def group_gap(
    frame: pd.DataFrame,
    label: str,
    stratum: str,
    levels: tuple[str, str],
    *,
    site: str = "",
    view: str = "both",
) -> GapEstimate:
    """False-negative rate difference between two demographic groups.

    The gap is ``rate_b − rate_a``, so a positive value means group ``b`` is missed
    more often. Levels are ordered by the study's contrast definition, not by the
    data, so the sign means the same thing at every site.
    """
    if stratum not in frame.columns:
        raise FairnessError(f"frame lacks the stratum column {stratum!r}")
    a, b = levels
    block_a = frame[frame[stratum] == a]
    block_b = frame[frame[stratum] == b]
    rate_a, rate_b = false_negative_rate(block_a, label), false_negative_rate(block_b, label)
    truth = f"{label}_true"
    return GapEstimate(
        label=label, site=site, stratum=stratum, level_a=a, level_b=b,
        rate_a=rate_a, rate_b=rate_b, gap=rate_b - rate_a,
        n_a=int((block_a[truth] == 1).sum()), n_b=int((block_b[truth] == 1).sum()),
        view=view,
    )


def within_view_gaps(
    frame: pd.DataFrame,
    label: str,
    stratum: str,
    levels: tuple[str, str],
    *,
    site: str = "",
    view_col: str = "view",
) -> list[GapEstimate]:
    """The same gap computed inside each acquisition view.

    Every patient in one of these comparisons received the same kind of radiograph,
    so a gap surviving here is not explained by *AP/PA composition*.

    That is a narrower claim than "not explained by acquisition". Projection is one
    observable feature of how an image was obtained; portable versus fixed equipment,
    patient positioning, exposure settings, supine versus erect, device presence and
    clinical acuity, which may underlie several of these, are unmeasured here and
    remain plausible pathways. A within-view gap rules out the composition of AP and PA
    films, not acquisition as a whole.
    """
    return [
        group_gap(frame[frame[view_col] == view], label, stratum, levels,
                  site=site, view=str(view))
        for view in sorted(frame[view_col].dropna().unique())
    ]


# --- Standardisation ---


def reference_distribution(
    frame: pd.DataFrame,
    label: str,
    strata: tuple[str, ...] = DEFAULT_ADJUSTMENT_STRATA,
) -> pd.Series:
    """The demographic distribution both acquisition arms are reweighted to.

    Taken from the site's own disease-positive patients, pooled across views. Using
    the combined population rather than an external standard keeps the reweighting as
    small as it can be while still equalising the arms - each arm moves toward the
    site's own case mix rather than toward an arbitrary target, so the standardised
    rate describes a population that site actually treats.
    """
    positives = frame[frame[f"{label}_true"] == 1]
    if not len(positives):
        return pd.Series(dtype=float)
    counts = positives.groupby(list(strata)).size()
    return counts / counts.sum()


def standardise_by_strata(
    frame: pd.DataFrame,
    label: str,
    reference: pd.Series,
    strata: tuple[str, ...] = DEFAULT_ADJUSTMENT_STRATA,
) -> float:
    """False-negative rate this arm would show under the reference demographics.

    Direct standardisation: each stratum's observed rate is kept as it is and
    reweighted to the reference share. Nothing is dropped and no patient is
    duplicated - only the weight each demographic stratum carries changes.

    Returns ``nan`` if any referenced stratum has no positive patients in this arm: a
    rate cannot be assigned to a stratum the arm never contained, and assuming one
    would be extrapolation rather than reweighting.
    """
    positives = frame[frame[f"{label}_true"] == 1]
    if not len(positives) or reference.empty:
        return float("nan")

    predicted = f"{label}_predicted"
    _require_decisions(positives, predicted)
    total = 0.0
    for key, weight in reference.items():
        mask = np.ones(len(positives), dtype=bool)
        values = key if isinstance(key, tuple) else (key,)
        for column, value in zip(strata, values, strict=True):
            mask &= (positives[column] == value).to_numpy()
        if not mask.any():
            return float("nan")
        total += weight * float((positives.loc[mask, predicted] == 0).mean())
    return total


def standardise_rate(
    frame: pd.DataFrame,
    label: str,
    *,
    reference: dict[str, float] | None = None,
    view_col: str = "view",
) -> float:
    """Superseded: rate under a common acquisition mixture.

    The primary standardisation is :func:`standardise_by_strata`, which
    reweights acquisition arms to a common demographic distribution.

    Direct standardisation: the within-view rates are kept as observed and reweighted
    to the reference mixture. Nothing is dropped and no patient is duplicated - only
    the weight each view carries changes.

    Returns ``nan`` if any referenced view has no positive patients, since a rate
    cannot be assigned to a view the group never received.
    """
    reference = reference or DEFAULT_REFERENCE_MIX
    total = 0.0
    for view, weight in reference.items():
        block = frame[frame[view_col] == view]
        rate = false_negative_rate(block, label)
        if np.isnan(rate):
            return float("nan")
        total += weight * rate
    return total


def positivity_report(
    frame: pd.DataFrame,
    label: str,
    stratum: str,
    levels: tuple[str, str],
    *,
    reference: dict[str, float] | None = None,
    view_col: str = "view",
    min_positives: int = MIN_POSITIVES_PER_CELL,
    max_reweight_distance: float = MAX_REWEIGHT_DISTANCE,
) -> tuple[bool, str, pd.DataFrame]:
    """Superseded: positivity for the demographic-primary design.

    The primary check is :func:`demographic_support`.

    Two distinct problems, both invisible to a power calculation.

    **Sparse cells.** Where a group has few positive patients in a view, that view's
    rate is estimated from almost nothing and then given substantial weight in the
    standardised figure.

    **Distant reweighting.** A group that is 90% PA can hold ample positives in both
    views and still be reweighted from 0.10 to 0.50 AP - a fivefold change in the
    weight carried by its smallest stratum. The standardised rate is then dominated
    by the group's least representative patients, and the estimate is closer to an
    extrapolation than a reweighting. ``max_reweight_distance`` bounds how far the
    observed mixture may sit from the reference.

    Returns
    -------
    (ok, note, detail)
        ``detail`` carries per-group cell counts and observed proportions, so the
        notebook can report the actual mixture rather than only a verdict.
    """
    reference = reference or DEFAULT_REFERENCE_MIX
    truth = f"{label}_true"
    rows, problems = [], []

    for level in levels:
        block = frame[frame[stratum] == level]
        positives = block[block[truth] == 1]
        total = len(positives)
        for view, weight in reference.items():
            n = int((positives[view_col] == view).sum())
            observed = n / total if total else float("nan")
            distance = abs(observed - weight) if total else float("nan")
            rows.append({
                "level": level, "view": view, "n_positive": n,
                "observed_share": round(observed, 4) if total else float("nan"),
                "reference_weight": weight,
                "reweight_distance": round(distance, 4) if total else float("nan"),
            })
            if n < min_positives:
                problems.append(f"{level}/{view}: {n} positives")
            elif not np.isnan(distance) and distance > max_reweight_distance:
                problems.append(
                    f"{level}/{view}: observed {observed:.2f} reweighted to {weight:.2f}"
                )

    return (not problems), "; ".join(problems), pd.DataFrame(rows)


def standardised_gap(
    frame: pd.DataFrame,
    label: str,
    stratum: str,
    levels: tuple[str, str],
    *,
    reference: dict[str, float] | None = None,
    view_col: str = "view",
) -> float:
    """Gap between groups when both carry the reference acquisition mixture."""
    a, b = levels
    rate_a = standardise_rate(frame[frame[stratum] == a], label,
                              reference=reference, view_col=view_col)
    rate_b = standardise_rate(frame[frame[stratum] == b], label,
                              reference=reference, view_col=view_col)
    return rate_b - rate_a


def _legacy_delta_gap(
    frame: pd.DataFrame,
    label: str,
    stratum: str,
    levels: tuple[str, str],
    *,
    site: str = "",
    reference: dict[str, float] | None = None,
    view_col: str = "view",
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
    min_positives_for_positivity: int = MIN_POSITIVES_PER_CELL,
    equivalence_margin: float = EQUIVALENCE_MARGIN,
) -> StandardisedGap:
    """Superseded: demographic-primary ΔGap, retained for the supplementary lane.

    The primary analysis is :func:`analyse_acquisition`. This standardises
    demographic groups to a common acquisition mixture, which is the previous
    design's estimand.

    Each replicate resamples patients *once* and recomputes both gaps from the same
    resample, so the correlation between them is preserved. Differencing two
    separately-estimated intervals would treat them as independent and inflate the
    uncertainty on ΔGap, which is the quantity the study's conclusion rests on.

    Resampling is at the patient level, matching the unit of analysis - one image per
    patient - so no clustering correction is needed.
    """
    raw = standardised = None
    raw = group_gap(frame, label, stratum, levels, site=site).gap
    standardised = standardised_gap(frame, label, stratum, levels,
                                    reference=reference, view_col=view_col)

    ok, note, _ = positivity_report(frame, label, stratum, levels, reference=reference,
                                    view_col=view_col,
                                    min_positives=min_positives_for_positivity)

    arrays = _as_arrays(frame, label, stratum, levels, view_col=view_col)
    reference = reference or DEFAULT_REFERENCE_MIX
    rng = np.random.default_rng(seed)
    n_positive = arrays["n"]

    raw_draws, std_draws, delta_draws, magnitude_draws = [], [], [], []
    discarded = 0
    for _ in range(replicates):
        order = rng.integers(0, n_positive, n_positive)
        r, st = _gaps_from_arrays(arrays, order, reference)
        if np.isnan(r) or np.isnan(st):
            discarded += 1
            continue
        raw_draws.append(r)
        std_draws.append(st)
        delta_draws.append(r - st)
        magnitude_draws.append(abs(st) - abs(r))

    def interval(draws: list[float]) -> tuple[float, float]:
        if len(draws) < 100:
            return float("nan"), float("nan")
        low, high = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
        return float(np.percentile(draws, low)), float(np.percentile(draws, high))

    delta_low, delta_high = interval(delta_draws)
    magnitude_low, magnitude_high = interval(magnitude_draws)
    truth = f"{label}_true"
    return StandardisedGap(
        label=label, site=site, stratum=stratum,
        gap_raw=raw, gap_standardised=standardised, delta=raw - standardised,
        delta_ci_low=delta_low, delta_ci_high=delta_high,
        magnitude_change=abs(standardised) - abs(raw),
        magnitude_ci_low=magnitude_low, magnitude_ci_high=magnitude_high,
        raw_ci=interval(raw_draws), standardised_ci=interval(std_draws),
        positivity_ok=ok, positivity_note=note,
        equivalence_margin=equivalence_margin,
        usable_replicates=len(delta_draws), attempted_replicates=replicates,
        n_a=int(((frame[stratum] == levels[0]) & (frame[truth] == 1)).sum()),
        n_b=int(((frame[stratum] == levels[1]) & (frame[truth] == 1)).sum()),
    )


def bootstrap_gap_ci(
    frame: pd.DataFrame,
    label: str,
    stratum: str,
    levels: tuple[str, str],
    *,
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
    view_col: str = "view",
) -> tuple[float, float]:
    """Patient bootstrap interval for a single gap.

    Resamples an index over disease-positive patients rather than the frame itself:
    the rate has positives as its denominator, so no other row can affect it, and
    working on arrays keeps each replicate to a few numpy operations.
    """
    arrays = _as_arrays(frame, label, stratum, levels, view_col=view_col)
    rng = np.random.default_rng(seed)
    n_positive = arrays["n"]
    missed, is_a, is_b = arrays["missed"], arrays["is_a"], arrays["is_b"]

    draws = []
    for _ in range(replicates):
        order = rng.integers(0, n_positive, n_positive)
        gap = _rate(missed[order], is_b[order]) - _rate(missed[order], is_a[order])
        if not np.isnan(gap):
            draws.append(gap)
    if len(draws) < 100:
        return float("nan"), float("nan")
    low, high = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return float(np.percentile(draws, low)), float(np.percentile(draws, high))




# --- Primary analysis: acquisition as the exposure ---


def add_age_band(
    frame: pd.DataFrame,
    *,
    edges: tuple[int, ...] = DEFAULT_AGE_BANDS,
    labels: tuple[str, ...] = DEFAULT_AGE_BAND_LABELS,
    column: str = "age_band",
    on_unbanded: str = "raise",
) -> pd.DataFrame:
    """Attach the standardisation age bands, from the pre-specified edges.

    Parameters
    ----------
    on_unbanded
        What to do with an age that is missing or outside ``edges``.
        ``"raise"`` refuses; ``"drop"`` removes those rows. An unbanded age must
        not reach the analysis, where it would form a stratum of its own and be
        given a standardisation weight.

    Raises
    ------
    FairnessError
        If ``age`` is absent, or rows cannot be banded under ``"raise"``.
    """
    if "age" not in frame.columns:
        raise FairnessError("frame has no 'age' column to band")
    if on_unbanded not in ("raise", "drop"):
        raise FairnessError(f"unknown on_unbanded mode: {on_unbanded!r}")

    out = frame.copy()
    banded = pd.cut(out["age"], bins=list(edges), labels=list(labels),
                    right=False, include_lowest=True)
    unbanded = banded.isna()
    if unbanded.any():
        if on_unbanded == "raise":
            ages = out.loc[unbanded, "age"]
            raise FairnessError(
                f"{int(unbanded.sum())} row(s) have an age outside {edges[0]}-"
                f"{edges[-1] - 1} or missing (e.g. {ages.head(3).tolist()}); "
                "band them explicitly or pass on_unbanded='drop'"
            )
        out = out.loc[~unbanded].copy()
        banded = banded.loc[~unbanded]

    out[column] = banded.astype(str)
    return out


def acquisition_gap(
    frame: pd.DataFrame,
    label: str,
    *,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    site: str = "",
) -> GapEstimate:
    """Stage one: the raw difference in missed-diagnosis rate between AP and PA.

    ``gap = FNR_AP − FNR_PA``, so a positive value means disease is missed more often
    on AP films. Computed among disease-positive patients, using the label's whole
    positive cohort split two ways.
    """
    reference, exposed = levels
    if view_col not in frame.columns:
        raise FairnessError(f"frame lacks the {view_col!r} column")
    arm_ref = frame[frame[view_col] == reference]
    arm_exp = frame[frame[view_col] == exposed]
    truth = f"{label}_true"
    return GapEstimate(
        label=label, site=site, stratum=view_col,
        level_a=reference, level_b=exposed,
        rate_a=false_negative_rate(arm_ref, label),
        rate_b=false_negative_rate(arm_exp, label),
        gap=false_negative_rate(arm_exp, label) - false_negative_rate(arm_ref, label),
        n_a=int((arm_ref[truth] == 1).sum()), n_b=int((arm_exp[truth] == 1).sum()),
        view="both",
    )


def demographic_support(
    frame: pd.DataFrame,
    label: str,
    *,
    strata: tuple[str, ...] = DEFAULT_ADJUSTMENT_STRATA,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    min_positives: int = MIN_POSITIVES_PER_CELL,
    max_reweight_distance: float = MAX_REWEIGHT_DISTANCE,
    max_reweight_ratio: float = MAX_REWEIGHT_RATIO,
) -> tuple[bool, str, pd.DataFrame]:
    """Can both acquisition arms be reweighted to a common demographic distribution?

    This is the positivity condition for *this* design, and it runs in the opposite
    direction to a demographic-fairness one. There, the question is whether each
    demographic group contains both views. Here it is whether each acquisition arm
    contains enough patients in every demographic stratum used for standardisation -
    because a stratum absent from the AP arm has no rate to reweight, and one barely
    present has a rate estimated from almost nothing that then carries the reference
    weight.

    Both failure modes are invisible to the power gate, which sees only arm totals: an
    arm of three thousand positives can still hold four patients aged 18-39.

    Returns
    -------
    (ok, note, detail)
        ``detail`` gives, per arm and stratum, the positive count, the arm's observed
        share, the reference share it will be moved to, and the distance between them.
        Where decisions are present it also gives the stratum's false-negative rate.
        ``support_issue`` names the first criterion a row fails, and
        ``dropped_reference_weight`` is the reference share of strata absent from an
        arm, which the point estimate excludes.
    """
    reference = reference_distribution(frame, label, strata=strata)
    if reference.empty:
        return False, "no positive patients", pd.DataFrame()

    truth, predicted = f"{label}_true", f"{label}_predicted"
    has_decisions = predicted in frame.columns
    rows, problems = [], []
    absent_strata: set[str] = set()
    for arm in levels:
        positives = frame[(frame[view_col] == arm) & (frame[truth] == 1)]
        total = len(positives)
        for key, target in reference.items():
            values = key if isinstance(key, tuple) else (key,)
            mask = np.ones(len(positives), dtype=bool)
            for column, value in zip(strata, values, strict=True):
                mask &= (positives[column] == value).to_numpy()
            n = int(mask.sum())
            observed = n / total if total else float("nan")
            distance = abs(observed - target) if total else float("nan")
            ratio = (float(target) / observed) if observed else float("inf")
            fnr = float("nan")
            if has_decisions and n:
                fnr = float((positives.loc[mask, predicted] == 0).mean())
            name = f"{arm}/{'x'.join(str(v) for v in values)}"
            issue = ""
            if n < min_positives:
                issue = f"fewer than {min_positives} positives"
            elif ratio > max_reweight_ratio:
                issue = f"weight ratio above {max_reweight_ratio}"
            elif not np.isnan(distance) and distance > max_reweight_distance:
                issue = f"reweight distance above {max_reweight_distance}"
            if n == 0:
                absent_strata.add(" x ".join(str(v) for v in values))
            rows.append({
                "arm": arm, "stratum": " x ".join(str(v) for v in values),
                "n_positive": n,
                "observed_share": round(observed, 4) if total else float("nan"),
                "reference_share": round(float(target), 4),
                "reweight_distance": round(distance, 4) if total else float("nan"),
                "reweight_ratio": round(ratio, 2) if np.isfinite(ratio) else float("inf"),
                "fnr": fnr,
                "support_issue": issue,
            })
            if n < min_positives:
                problems.append(f"{name}: {n} positives")
            elif ratio > max_reweight_ratio:
                problems.append(f"{name}: weight multiplied {ratio:.1f}x")
            elif not np.isnan(distance) and distance > max_reweight_distance:
                problems.append(
                    f"{name}: observed {observed:.2f} reweighted to {float(target):.2f}"
                )
    detail = pd.DataFrame(rows)
    detail["dropped_reference_weight"] = float(sum(
        float(weight) for key, weight in reference.items()
        if " x ".join(str(v) for v in (key if isinstance(key, tuple) else (key,)))
        in absent_strata
    ))
    return (not problems), "; ".join(problems), detail


@dataclass
class AcquisitionAnalysis:
    """The primary result for one label at one site."""

    label: str
    site: str
    raw: GapEstimate
    standardised: StandardisedGap
    support: pd.DataFrame = field(default_factory=pd.DataFrame)
    notes: list[str] = field(default_factory=list)
    standardised_rates: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    draws: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def as_row(self) -> dict:
        row = self.standardised.as_row()
        row.update({
            "fnr_PA": self.raw.rate_a, "fnr_AP": self.raw.rate_b,
            "n_PA": self.raw.n_a, "n_AP": self.raw.n_b,
            "raw_significant": self.raw.significant,
            "notes": "; ".join(self.notes),
        })
        for level, (point, low, high) in self.standardised_rates.items():
            row.update({f"fnr_std_{level}": point, f"fnr_std_{level}_ci_low": low,
                        f"fnr_std_{level}_ci_high": high})
        return row


def analyse_acquisition(
    frame: pd.DataFrame,
    label: str,
    *,
    site: str = "",
    strata: tuple[str, ...] = DEFAULT_ADJUSTMENT_STRATA,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
    equivalence_margin: float = EQUIVALENCE_MARGIN,
    min_positives: int = MIN_POSITIVES_PER_CELL,
    max_reweight_distance: float = MAX_REWEIGHT_DISTANCE,
    max_reweight_ratio: float = MAX_REWEIGHT_RATIO,
    max_dropped_share: float = MAX_DROPPED_SHARE,
) -> AcquisitionAnalysis:
    """Estimate the raw and standardised AP-PA gaps and the change between them.

    Three quantities, from one pass over the disease-positive patients:

    1. ``Gap_raw = FNR_AP − FNR_PA`` — do AP films miss more disease?
    2. ``Gap_standardised`` — the same difference with both arms reweighted to the
       site's own demographic distribution, so they are comparable on age and sex.
    3. ``ΔGap = Gap_raw − Gap_standardised`` — the signed shift, retained for
       continuity, and ``|Gap_standardised| − |Gap_raw|``, the change in
       disparity *magnitude*, which is what the verdict reads. Severity,
       mobility, positioning, equipment and care setting are unmeasured, so
       neither establishes acquisition causality.

    One patient-level bootstrap serves all three, so the correlation between the
    raw and standardised gaps reaches the interval on their difference. Each
    replicate also rebuilds the reference distribution from its own resample: the
    standardisation target is estimated, and holding it fixed would omit its
    sampling error from the interval on ΔGap. The point estimate uses the
    observed-sample reference.

    The standardised rate of each arm is returned alongside, with intervals from the
    same replicates as the standardised gap. The draws are kept on the result, not
    exported, for supplementary intervals at other confidence levels.
    """
    notes: list[str] = []
    truth, predicted = f"{label}_true", f"{label}_predicted"
    for column in (truth, predicted, view_col, *strata):
        if column not in frame.columns:
            raise FairnessError(f"frame lacks {column!r}")

    raw_estimate = acquisition_gap(frame, label, view_col=view_col,
                                   levels=levels, site=site)
    ok, note, support = demographic_support(
        frame, label, strata=strata, view_col=view_col, levels=levels,
        min_positives=min_positives, max_reweight_distance=max_reweight_distance,
        max_reweight_ratio=max_reweight_ratio)
    if not ok:
        notes.append(f"demographic support: {note}")

    positives = frame[frame[truth] == 1]
    _require_decisions(positives, predicted)
    missed = (positives[predicted] == 0).to_numpy()
    is_ref = (positives[view_col] == levels[0]).to_numpy()
    is_exp = (positives[view_col] == levels[1]).to_numpy()
    stratum_code, _ = pd.factorize(
        pd.MultiIndex.from_frame(positives[list(strata)])
    )
    n_strata = int(stratum_code.max()) + 1 if len(stratum_code) else 0

    def gaps(order: np.ndarray | None) -> tuple[float, float, int, float, float]:
        """Raw and standardised gaps for one resample, strata dropped, and arm rates.

        The reference is rebuilt from ``order`` rather than held fixed, so its
        sampling error enters the interval. A stratum absent from either arm in
        this resample is excluded and the remaining weights renormalised, rather
        than the whole replicate being discarded: discarding would retain only
        the resamples in which thin strata happened to survive.
        """
        m = missed if order is None else missed[order]
        ref = is_ref if order is None else is_ref[order]
        exp = is_exp if order is None else is_exp[order]
        code = stratum_code if order is None else stratum_code[order]

        raw = _rate(m, exp) - _rate(m, ref)
        if not n_strata:
            return raw, float("nan"), 0, float("nan"), float("nan")

        counts = np.bincount(code, minlength=n_strata)
        rates = np.zeros((2, n_strata))
        usable = np.zeros(n_strata, dtype=bool)
        for stratum in range(n_strata):
            if counts[stratum] == 0:
                continue
            in_stratum = code == stratum
            cells = (exp & in_stratum, ref & in_stratum)
            if not (cells[0].any() and cells[1].any()):
                continue
            rates[0, stratum] = float(m[cells[0]].mean())
            rates[1, stratum] = float(m[cells[1]].mean())
            usable[stratum] = True

        dropped = int((counts > 0).sum() - usable.sum())
        weights = counts * usable
        total_weight = weights.sum()
        if total_weight == 0:
            return raw, float("nan"), dropped, float("nan"), float("nan")

        weights = weights / total_weight
        standardised = float((weights * (rates[0] - rates[1])).sum())
        return (raw, standardised, dropped,
                float((weights * rates[0]).sum()), float((weights * rates[1]).sum()))

    raw_point, std_point, point_dropped, exp_point, ref_point = gaps(None)
    if point_dropped:
        notes.append(
            f"{point_dropped} stratum/strata absent from one arm and excluded "
            "from the point estimate"
        )

    rng = np.random.default_rng(seed)
    n = len(missed)
    raw_draws, std_draws, delta_draws, magnitude_draws = [], [], [], []
    exp_draws, ref_draws = [], []
    replicates_with_dropped = 0
    for _ in range(replicates):
        order = rng.integers(0, n, n)
        r, st, dropped, rate_exp, rate_ref = gaps(order)
        # Preserving valid raw replicates independently of standardisation
        if not np.isnan(r):
            raw_draws.append(r)
        if np.isnan(r) or np.isnan(st):
            continue
        replicates_with_dropped += bool(dropped)
        std_draws.append(st)
        delta_draws.append(r - st)
        magnitude_draws.append(abs(st) - abs(r))
        exp_draws.append(rate_exp)
        ref_draws.append(rate_ref)

    def interval(draws: list[float]) -> tuple[float, float]:
        if len(draws) < 100:
            return float("nan"), float("nan")
        low, high = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
        return float(np.percentile(draws, low)), float(np.percentile(draws, high))

    raw_estimate.ci_low, raw_estimate.ci_high = interval(raw_draws)
    delta_low, delta_high = interval(delta_draws)
    magnitude_low, magnitude_high = interval(magnitude_draws)

    standardised = StandardisedGap(
        label=label, site=site, stratum=view_col,
        gap_raw=raw_point, gap_standardised=std_point,
        delta=raw_point - std_point,
        delta_ci_low=delta_low, delta_ci_high=delta_high,
        magnitude_change=abs(std_point) - abs(raw_point),
        magnitude_ci_low=magnitude_low, magnitude_ci_high=magnitude_high,
        raw_ci=interval(raw_draws), standardised_ci=interval(std_draws),
        positivity_ok=ok, positivity_note=note,
        equivalence_margin=equivalence_margin,
        usable_replicates=len(delta_draws), attempted_replicates=replicates,
        n_a=raw_estimate.n_a, n_b=raw_estimate.n_b,
        ci_level=ci, seed=seed, reference_method=_REFERENCE_METHOD,
    )
    standardised.replicates_with_dropped_strata = replicates_with_dropped
    standardised_rates = {
        levels[1]: (exp_point, *interval(exp_draws)),
        levels[0]: (ref_point, *interval(ref_draws)),
    }
    draws = {name: np.asarray(values, dtype=float) for name, values in (
        ("raw", raw_draws), ("standardised", std_draws), ("delta", delta_draws),
        ("magnitude", magnitude_draws), (f"fnr_std_{levels[1]}", exp_draws),
        (f"fnr_std_{levels[0]}", ref_draws))}
    if replicates_with_dropped:
        share = replicates_with_dropped / max(1, replicates)
        notes.append(
            f"{replicates_with_dropped} of {replicates} replicates "
            f"({share:.1%}) excluded a stratum absent from one arm"
        )
        if share > max_dropped_share:
            notes.append(
                f"stratum exclusion exceeded {max_dropped_share:.0%}; the "
                "standardised estimate rests on an unstable stratification"
            )
            standardised.positivity_ok = False
    # Treating wholesale replicate loss as a positivity failure, not a narrow interval
    discarded = replicates - len(delta_draws)
    if discarded:
        share = discarded / max(1, replicates)
        notes.append(
            f"{discarded} of {replicates} replicates ({share:.1%}) yielded no "
            "usable stratum and were discarded"
        )
        if share > max_dropped_share:
            notes.append(
                f"discarded replicates exceeded {max_dropped_share:.0%}; the "
                "interval describes only the resamples that could be standardised"
            )
            standardised.positivity_ok = False
    return AcquisitionAnalysis(label=label, site=site, raw=raw_estimate,
                               standardised=standardised, support=support, notes=notes,
                               standardised_rates=standardised_rates, draws=draws)


# --- Interaction ---


def interaction_model(
    frame: pd.DataFrame,
    label: str,
    stratum: str,
    *,
    adjust_for: list[str] | None = None,
    view_col: str = "view",
    site: str = "",
    min_events_per_cell: int = 10,
) -> pd.DataFrame:
    """Does the demographic effect on missed diagnosis depend on acquisition?

    Fitted among disease-positive patients only, since a false negative is undefined
    elsewhere::

        error ~ demographic + <other demographics> + view + demographic:view

    The other demographic terms matter for the reason the stratified gaps cannot
    address: if older patients skew female and the model performs differently by sex,
    part of an apparent age effect is a sex effect. Adjusting estimates the
    demographic association holding the measured competitors constant.

    The interaction coefficient is the test that acquisition *modifies* the
    disparity, rather than the two merely co-occurring.

    Returns
    -------
    DataFrame
        Coefficients, odds ratios, intervals and p-values, with the interaction row
        marked.
    """
    import statsmodels.formula.api as smf

    truth, predicted = f"{label}_true", f"{label}_predicted"
    positives = frame[frame[truth] == 1].copy()
    if len(positives) < 30:
        raise FairnessError(
            f"{label} at {site or 'this site'}: {len(positives)} positive patients is "
            "too few to fit an interaction model"
        )

    _require_decisions(positives, predicted)
    positives["error"] = (positives[predicted] == 0).astype(int)
    if positives["error"].nunique() < 2:
        raise FairnessError(f"{label}: the model made no errors, or only errors")

    cells = positives.groupby([stratum, view_col])["error"].agg(["size", "sum"])
    cells["non_events"] = cells["size"] - cells["sum"]
    empty = cells[(cells["sum"] == 0) | (cells["non_events"] == 0)]
    if len(empty):
        raise FairnessError(
            f"{label} at {site or 'this site'}: separation in "
            f"{len(empty)} of {len(cells)} demographic x view cell(s) "
            f"({empty.index.tolist()[:3]}); the interaction is not identified"
        )
    thin = cells[cells[["sum", "non_events"]].min(axis=1) < min_events_per_cell]
    if len(thin):
        raise FairnessError(
            f"{label} at {site or 'this site'}: fewer than {min_events_per_cell} "
            f"events or non-events in {len(thin)} cell(s) "
            f"({thin.index.tolist()[:3]}); the odds ratio would be unstable"
        )

    adjust_for = [c for c in (adjust_for or []) if c in positives.columns and c != stratum]
    terms = [f"C({stratum})", f"C({view_col})", f"C({stratum}):C({view_col})"]
    terms += [f"C({c})" if positives[c].dtype == object else c for c in adjust_for]
    formula = "error ~ " + " + ".join(terms)

    model = smf.logit(formula, data=positives).fit(disp=0)
    if not getattr(model.mle_retvals, "get", lambda *_: True)("converged", True):
        raise FairnessError(
            f"{label} at {site or 'this site'}: the interaction model did not "
            "converge; its coefficients are not interpretable"
        )
    summary = pd.DataFrame({
        "term": model.params.index,
        "coefficient": model.params.to_numpy(),
        "odds_ratio": np.exp(model.params.to_numpy()),
        "ci_low": np.exp(model.conf_int()[0].to_numpy()),
        "ci_high": np.exp(model.conf_int()[1].to_numpy()),
        "p_value": model.pvalues.to_numpy(),
    })
    summary.insert(0, "label", label)
    summary.insert(1, "site", site)
    summary["is_interaction"] = summary["term"].str.contains(":")
    return summary


# --- Multiplicity ---


def two_proportion_test(
    frame: pd.DataFrame,
    label: str,
    *,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    ci: float = 0.95,
) -> dict:
    """Two-sided test of the raw AP-PA false-negative rate difference.

    A pre-specified test of the confirmatory quantity, so multiplicity can be
    controlled without inverting a percentile interval through a normal quantile.
    Uses the pooled-variance normal approximation for a difference in
    proportions, computed among disease-positive patients.

    Returns
    -------
    dict
        ``n_a``, ``n_b``, ``rate_a``, ``rate_b``, ``difference``, ``z``,
        ``p_value``, ``ci_low``, ``ci_high``.

    Raises
    ------
    FairnessError
        If either arm has no disease-positive patients.
    """
    from scipy.stats import norm

    truth, predicted = f"{label}_true", f"{label}_predicted"
    if truth not in frame.columns or predicted not in frame.columns:
        raise FairnessError(f"frame lacks {truth} or {predicted}")

    reference, exposed = levels
    positives = frame[frame[truth] == 1]
    _require_decisions(positives, predicted)
    arms = {}
    for name in (reference, exposed):
        arm = positives[positives[view_col] == name]
        if arm.empty:
            raise FairnessError(f"{label}: no positive patients in the {name} arm")
        arms[name] = ((arm[predicted] == 0).sum(), len(arm))

    misses_a, n_a = arms[reference]
    misses_b, n_b = arms[exposed]
    rate_a, rate_b = misses_a / n_a, misses_b / n_b
    pooled = (misses_a + misses_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))

    if se == 0:
        z, p_value = 0.0, 1.0
    else:
        z = (rate_b - rate_a) / se
        p_value = float(2 * norm.sf(abs(z)))

    # Applying unpooled variance to the interval; the test uses pooled
    se_unpooled = np.sqrt(
        rate_a * (1 - rate_a) / n_a + rate_b * (1 - rate_b) / n_b
    )
    half = float(norm.ppf(0.5 + ci / 2) * se_unpooled)
    difference = float(rate_b - rate_a)

    return {
        "n_a": int(n_a), "n_b": int(n_b),
        "rate_a": float(rate_a), "rate_b": float(rate_b),
        "difference": difference,
        "z": float(z), "p_value": p_value,
        "ci_low": difference - half, "ci_high": difference + half,
    }


def per_fold_gaps(
    frame: pd.DataFrame,
    labels: list[str],
    *,
    fold_col: str = "fold",
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    site: str = "",
    ci: float = 0.95,
) -> pd.DataFrame:
    """Raw AP-PA gap within each fold, as a description of estimation stability.

    Folds share training patients, so they are not independent replications. No
    p-value is given, and the spread across folds is not a standard error.
    """
    reference, exposed = levels
    rows = []
    for label in labels:
        for fold in sorted(np.unique(frame[fold_col].to_numpy()).tolist()):
            block = frame[frame[fold_col] == fold]
            row = {"site": site, "label": label, "fold": fold}
            try:
                test = two_proportion_test(block, label, view_col=view_col,
                                           levels=levels, ci=ci)
            except FairnessError as exc:
                rows.append({**row, "note": str(exc)})
                continue
            rows.append({
                **row,
                f"n_{reference}": test["n_a"], f"n_{exposed}": test["n_b"],
                f"missed_{reference}": int(round(test["rate_a"] * test["n_a"])),
                f"missed_{exposed}": int(round(test["rate_b"] * test["n_b"])),
                f"fnr_{reference}": test["rate_a"], f"fnr_{exposed}": test["rate_b"],
                "gap_raw": test["difference"],
                "ci_low": test["ci_low"], "ci_high": test["ci_high"], "note": "",
            })
    return pd.DataFrame(rows)


def _percentile_interval(draws: np.ndarray, ci: float) -> tuple[float, float]:
    """Percentile interval, or ``nan`` with fewer than 100 draws."""
    if len(draws) < 100:
        return float("nan"), float("nan")
    low, high = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return float(np.percentile(draws, low)), float(np.percentile(draws, high))


def paired_arm_contrast(
    first: pd.DataFrame,
    second: pd.DataFrame,
    label: str,
    *,
    view_col: str = "view",
    levels: tuple[str, str] = ("PA", "AP"),
    id_col: str = "patient_id",
    fold_col: str = "fold",
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Raw AP-PA gap under two decision sets for the same patients, and the change.

    Used to compare calibration arms. Each replicate resamples disease-positive
    patients once and recomputes both gaps from that resample, so the interval on
    the change keeps the pairing. ``delta_signed`` is ``gap_second - gap_first``;
    ``delta_magnitude`` is ``|gap_second| - |gap_first|``.

    Raises
    ------
    FairnessError
        If the frames differ in patients, labels, views, folds or eligibility, since
        only the decisions may differ between arms.
    """
    truth, predicted = f"{label}_true", f"{label}_predicted"
    for name, frame in (("first", first), ("second", second)):
        for column in (id_col, truth, predicted, view_col):
            if column not in frame.columns:
                raise FairnessError(f"{name} frame lacks {column!r}")
        if frame[id_col].duplicated().any():
            raise FairnessError(f"{name} frame has duplicated {id_col}")
    a = first.set_index(id_col).sort_index()
    b = second.set_index(id_col).sort_index()
    if not a.index.equals(b.index):
        raise FairnessError("the two arms hold different patients")
    checks = [(truth, "labels"), (view_col, "views")]
    if fold_col in a.columns and fold_col in b.columns:
        checks.append((fold_col, "folds"))
    for column, what in checks:
        left, right = a[column], b[column]
        same = (left == right) | (left.isna() & right.isna())
        if not same.all():
            raise FairnessError(f"the two arms disagree on {what} for {int((~same).sum())} "
                                "patient(s)")

    positive = (a[truth] == 1).to_numpy()
    _require_decisions(a[positive], predicted)
    _require_decisions(b[positive], predicted)
    eligible = a[truth].notna().to_numpy()
    called_a, called_b = a[predicted].to_numpy(), b[predicted].to_numpy()
    changed = int((called_a[eligible] != called_b[eligible]).sum())
    changed_pos = int((called_a[positive] != called_b[positive]).sum())

    missed_a = (a.loc[positive, predicted] == 0).to_numpy()
    missed_b = (b.loc[positive, predicted] == 0).to_numpy()
    views = a.loc[positive, view_col].to_numpy()
    is_ref, is_exp = views == levels[0], views == levels[1]

    def gaps(order: np.ndarray | None) -> tuple[float, float]:
        """Raw gap under each arm for one resample; ``None`` uses the observed sample."""
        ma = missed_a if order is None else missed_a[order]
        mb = missed_b if order is None else missed_b[order]
        ref = is_ref if order is None else is_ref[order]
        exp = is_exp if order is None else is_exp[order]
        return _rate(ma, exp) - _rate(ma, ref), _rate(mb, exp) - _rate(mb, ref)

    gap_a, gap_b = gaps(None)
    rng = np.random.default_rng(seed)
    n = len(missed_a)
    draws_a, draws_b = [], []
    for _ in range(replicates):
        ga, gb = gaps(rng.integers(0, n, n))
        if np.isnan(ga) or np.isnan(gb):
            continue
        draws_a.append(ga)
        draws_b.append(gb)
    da, db = np.asarray(draws_a), np.asarray(draws_b)
    row = {
        "label": label, "n_positive": int(n),
        f"n_{levels[0]}": int(is_ref.sum()), f"n_{levels[1]}": int(is_exp.sum()),
        "gap_first": gap_a, "gap_second": gap_b,
        "delta_signed": gap_b - gap_a,
        "delta_magnitude": abs(gap_b) - abs(gap_a),
        "decisions_changed": changed, "decisions_changed_share":
            changed / int(eligible.sum()) if eligible.any() else float("nan"),
        "positive_decisions_changed": changed_pos,
        "usable_replicates": len(da), "attempted_replicates": replicates,
        "ci_level": ci, "ci_method": "paired " + _CI_METHOD, "bootstrap_seed": seed,
    }
    for name, values in (("gap_first", da), ("gap_second", db), ("delta_signed", db - da),
                         ("delta_magnitude", np.abs(db) - np.abs(da))):
        row[f"{name}_ci_low"], row[f"{name}_ci_high"] = _percentile_interval(values, ci)
    return row


def bonferroni_intervals(
    analysis: AcquisitionAnalysis, family_size: int, *, alpha: float = 0.05
) -> dict:
    """Supplementary intervals at the Bonferroni level ``1 - alpha / family_size``.

    Taken from the draws ``analyse_acquisition`` already made, so no new resampling
    occurs. The primary intervals and decision rules are unaffected; ``verdict`` here
    is what the existing rule would read from these wider intervals.
    ``draws_per_tail`` is the expected number of draws beyond each bound, a measure
    of how stable the extreme percentiles are.
    """
    from dataclasses import replace

    if family_size < 1:
        raise FairnessError(f"family_size must be positive, got {family_size}")
    if not analysis.draws:
        raise FairnessError(f"{analysis.label}: no bootstrap draws were kept")
    level = 1 - alpha / family_size
    raw = _percentile_interval(analysis.draws["raw"], level)
    std = _percentile_interval(analysis.draws["standardised"], level)
    magnitude = _percentile_interval(analysis.draws["magnitude"], level)
    usable = len(analysis.draws["magnitude"])
    rewritten = replace(analysis.standardised, magnitude_ci_low=magnitude[0],
                        magnitude_ci_high=magnitude[1])
    return {
        "label": analysis.label, "site": analysis.site, "family_size": family_size,
        "ci_level": level, "ci_method": _CI_METHOD,
        "raw_bootstrap_ci_low": raw[0], "raw_bootstrap_ci_high": raw[1],
        "std_ci_low": std[0], "std_ci_high": std[1],
        "magnitude_ci_low": magnitude[0], "magnitude_ci_high": magnitude[1],
        "verdict": rewritten.verdict, "within_margin": rewritten.within_margin,
        "magnitude_direction": rewritten.magnitude_direction,
        "usable_replicates": usable,
        "draws_per_tail": usable * (1 - level) / 2,
        "status": "supplementary post hoc",
    }


def hierarchical_reading(frame: pd.DataFrame, *, meaningful: float) -> pd.DataFrame:
    """Add ``disparity_detected`` and ``reading``, the only verdict fit to report.

    A disparity needs a rejected test, a raw interval excluding zero and a gap of at
    least ``meaningful``. ``verdict`` is read only where that holds and positivity
    supported the standardisation.
    """
    out = frame.copy()
    interval_known = out["raw_ci_low"].notna() & out["raw_ci_high"].notna()
    excludes_zero = interval_known & ((out["raw_ci_low"] > 0) | (out["raw_ci_high"] < 0))
    detected = (out["reject"].fillna(False).astype(bool) & excludes_zero
                & (out["gap_raw"].abs() >= meaningful))
    supported = out["positivity_ok"].fillna(False).astype(bool)
    out["disparity_detected"] = detected
    out["reading"] = np.select(
        [~detected, ~supported],
        ["no disparity to interpret", "disparity detected; standardisation unsupported"],
        default=out["verdict"],
    )
    return out


def _require_p_values(p_values: list[float]) -> np.ndarray:
    """Refuse anything but a probability: a NaN would otherwise inherit its neighbour's rank."""
    values = np.asarray(p_values, dtype=float)
    invalid = ~((values >= 0) & (values <= 1))
    if invalid.any():
        raise FairnessError(
            f"{int(invalid.sum())} of {len(values)} p-value(s) are not in [0, 1]; an "
            "untested hypothesis cannot enter a corrected family"
        )
    return values


def holm_correct(p_values: list[float], alpha: float = 0.05) -> pd.DataFrame:
    """Holm-Bonferroni: strong family-wise error control for the confirmatory family.

    Chosen over plain Bonferroni because it is uniformly more powerful at the same
    guarantee, and over BH because the primary family makes confirmatory claims where
    a single false positive is the error to avoid.
    """
    values = _require_p_values(p_values)
    order = np.argsort(values)
    m = len(values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * values[idx])
        adjusted[idx] = min(1.0, running)

    return pd.DataFrame({
        "p_value": values, "p_adjusted": adjusted,
        "reject": adjusted <= alpha + _ALPHA_TOLERANCE,
    })


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> pd.DataFrame:
    """Benjamini-Hochberg: false-discovery control for the exploratory family.

    Appropriate where the aim is to surface candidates for later confirmation rather
    than to make claims, so tolerating a controlled share of false discoveries buys
    worthwhile power.
    """
    values = _require_p_values(p_values)
    order = np.argsort(values)
    m = len(values)
    adjusted = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running = min(running, m / (rank + 1) * values[idx])
        adjusted[idx] = min(1.0, running)
    return pd.DataFrame({
        "p_value": values, "p_adjusted": adjusted,
        "reject": adjusted <= alpha + _ALPHA_TOLERANCE,
    })


# --- One label, one site, one contrast ---


@dataclass
class LabelAnalysis:
    """Every estimate for one label, site, and demographic contrast."""

    label: str
    site: str
    stratum: str
    raw: GapEstimate
    within_view: list[GapEstimate] = field(default_factory=list)
    standardised: StandardisedGap | None = None
    interaction: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)


def _legacy_analyse_label(
    frame: pd.DataFrame,
    label: str,
    stratum: str,
    levels: tuple[str, str],
    *,
    site: str = "",
    adjust_for: list[str] | None = None,
    reference: dict[str, float] | None = None,
    replicates: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> LabelAnalysis:
    """Superseded: demographic-primary analysis, retained for the supplementary lane.

    The primary analysis is :func:`analyse_acquisition`.

    Raw gap, within-view gaps, the adjusted interaction model, and the standardised
    gap with ΔGap. Failures in any single component are recorded as notes rather than
    aborting the rest: an interaction model that will not converge should not cost
    you the gap estimates.
    """
    notes: list[str] = []

    raw = group_gap(frame, label, stratum, levels, site=site)
    raw.ci_low, raw.ci_high = bootstrap_gap_ci(
        frame, label, stratum, levels, replicates=replicates, ci=ci, seed=seed)

    views = []
    for estimate in within_view_gaps(frame, label, stratum, levels, site=site):
        block = frame[frame["view"] == estimate.view]
        estimate.ci_low, estimate.ci_high = bootstrap_gap_ci(
            block, label, stratum, levels, replicates=replicates, ci=ci, seed=seed)
        views.append(estimate)

    standardised = _legacy_delta_gap(frame, label, stratum, levels, site=site,
                                     reference=reference, replicates=replicates,
                                     ci=ci, seed=seed)

    interaction = None
    try:
        interaction = interaction_model(frame, label, stratum,
                                        adjust_for=adjust_for, site=site)
    except Exception as exc:
        notes.append(f"interaction model not fitted: {exc}")

    if not standardised.positivity_ok:
        notes.append(f"positivity: {standardised.positivity_note}")

    return LabelAnalysis(label=label, site=site, stratum=stratum, raw=raw,
                         within_view=views, standardised=standardised,
                         interaction=interaction, notes=notes)
