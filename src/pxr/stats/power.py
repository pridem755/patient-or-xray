"""AP-PA power gate and analysis-tier assignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "PowerError",
    "CellPower",
    "DEFAULT_AGE_THRESHOLD",
    "SUPPLEMENTARY_CONTRASTS",
    "DEFAULT_AGE_BANDS",
    "DEFAULT_AGE_BAND_LABELS",
    "add_age_band",
    "DEFAULT_EXPOSURE",
    "DEFAULT_EXPOSURE_LEVELS",
    "add_age_group",
    "simulate_power",
    "closed_form_power",
    "minimum_detectable_effect",
    "mde_seed_stability",
    "cell_positive_counts",
    "evaluate_cells",
    "apply_coarsening_ladder",
    "assign_tiers",
]


class PowerError(ValueError):
    """Raised when a power analysis is misspecified."""

DEFAULT_AGE_THRESHOLD: int = 65

DEFAULT_AGE_BANDS: tuple[int, ...] = (18, 40, 60, 80, 121)
DEFAULT_AGE_BAND_LABELS: tuple[str, ...] = ("18-39", "40-59", "60-79", "80+")

SUPPLEMENTARY_CONTRASTS: dict[str, tuple[str, str]] = {
    "sex": ("Female", "Male"),
    "age_group": ("<65", ">=65"),
}


DEFAULT_EXPOSURE = "view"
DEFAULT_EXPOSURE_LEVELS: tuple[str, str] = ("PA", "AP")


def add_age_band(
    df: pd.DataFrame,
    *,
    edges: tuple[int, ...] = DEFAULT_AGE_BANDS,
    labels: tuple[str, ...] = DEFAULT_AGE_BAND_LABELS,
    column: str = "age_band",
) -> pd.DataFrame:
    """Attach the standardisation age bands.

    Rows outside the bands are left missing and excluded from the imbalance
    report; the analysis refuses them outright.

    Raises
    ------
    PowerError
        If ``age`` is absent.
    """
    if "age" not in df.columns:
        raise PowerError("cohort has no 'age' column to band")
    out = df.copy()
    out[column] = pd.cut(out["age"], bins=list(edges), labels=list(labels),
                         right=False, include_lowest=True).astype("object")
    return out


@dataclass
class CellPower:
    """Power verdict for one inferential cell."""

    site: str
    label: str
    view: str
    stratum: str
    level_a: str
    level_b: str
    n_a: int
    n_b: int
    mde: float
    powered: bool


# --- Core power calculations ---


def add_age_group(
    df: pd.DataFrame,
    threshold: int = DEFAULT_AGE_THRESHOLD,
    column: str = "age_group",
    *,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Attach the binary age contrast used by the supplementary lane.

    This is not the primary stratification. Age x sex standardisation uses the
    four bands in :func:`add_age_band`; this binary split is retained only for
    the supplementary demographic analysis.

    Parameters
    ----------
    on_missing
        ``"raise"`` refuses a missing age; ``"drop"`` removes those rows. A
        missing age must not fall silently into the older group.

    Raises
    ------
    PowerError
        If ``age`` is absent, or missing under ``"raise"``.
    """
    if "age" not in df.columns:
        raise PowerError("cohort has no 'age' column")
    if on_missing not in ("raise", "drop"):
        raise PowerError(f"unknown on_missing mode: {on_missing!r}")

    out = df.copy()
    missing = out["age"].isna()
    if missing.any():
        if on_missing == "raise":
            raise PowerError(
                f"{int(missing.sum())} row(s) have no age; drop them explicitly or "
                "pass on_missing='drop'"
            )
        out = out.loc[~missing].copy()

    out[column] = np.where(out["age"] < threshold, f"<{threshold}", f">={threshold}")
    return out


def closed_form_power(
    n_a: int, n_b: int, p_a: float, p_b: float, alpha: float = 0.05
) -> float:
    """Normal-approximation power for a two-proportion difference.

    Provided for comparison and testing. :func:`simulate_power` is the primary
    routine because this approximation degrades in small cells, which is precisely
    where the gate has to make its decisions.
    """
    if min(n_a, n_b) < 1:
        return 0.0
    se = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    if se == 0:
        return 0.0 if p_a == p_b else 1.0
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    delta = abs(p_a - p_b)
    return float(
        stats.norm.cdf(delta / se - z_alpha) + stats.norm.cdf(-delta / se - z_alpha)
    )


def simulate_power(
    n_a: int,
    n_b: int,
    p_a: float,
    p_b: float,
    *,
    alpha: float = 0.05,
    replicates: int = 2000,
    rng: np.random.Generator | None = None,
) -> float:
    """Probability of detecting the difference ``p_a - p_b`` at these cell sizes.

    Simulates the sampling process directly: draw the number of missed positives in
    each group from its binomial, apply the two-proportion z-test with pooled
    standard error, and count rejections. Cells where either group has no positives
    have zero power by construction.

    Parameters
    ----------
    n_a, n_b
        Positive patients in each group - the denominators of the FNRs compared.
    p_a, p_b
        True false-negative rates under the alternative.
    alpha
        Two-sided significance level.
    replicates
        Simulation draws. 2,000 gives a power estimate accurate to about +-0.01.
    rng
        Seeded generator; required for reproducible tier assignment.

    Returns
    -------
    float
        Estimated power in [0, 1].

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> simulate_power(2000, 2000, 0.30, 0.35, rng=rng) > 0.8
    True
    >>> simulate_power(10, 10, 0.30, 0.35, rng=rng) < 0.2
    True
    """
    if min(n_a, n_b) < 1:
        return 0.0
    if not (0 <= p_a <= 1 and 0 <= p_b <= 1):
        raise PowerError(f"rates must lie in [0, 1], got p_a={p_a}, p_b={p_b}")
    if replicates < 1:
        raise PowerError(f"replicates must be positive, got {replicates}")
    rng = rng or np.random.default_rng()

    x_a = rng.binomial(n_a, p_a, size=replicates)
    x_b = rng.binomial(n_b, p_b, size=replicates)
    hat_a, hat_b = x_a / n_a, x_b / n_b

    pooled = (x_a + x_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (hat_a - hat_b) / se, 0.0)
    critical = stats.norm.ppf(1 - alpha / 2)
    return float(np.mean(np.abs(z) > critical))


def minimum_detectable_effect(
    n_a: int,
    n_b: int,
    *,
    baseline: float = 0.30,
    alpha: float = 0.05,
    target_power: float = 0.80,
    replicates: int = 2000,
    rng: np.random.Generator | None = None,
    tolerance: float = 0.002,
    max_iterations: int = 25,
) -> float:
    """Smallest FNR difference detectable at ``target_power``.

    Power increases monotonically with the true difference, so the effect is found
    by bisection on that difference. The upper group's rate is held at ``baseline``
    and the lower group's is moved away from it.

    Returns
    -------
    float
        The minimum detectable difference in percentage points expressed as a
        proportion (0.05 = 5 points), or ``nan`` when no difference within the
        feasible range reaches the target - meaning the cell cannot support the
        comparison at all.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> big = minimum_detectable_effect(5000, 5000, rng=rng)
    >>> small = minimum_detectable_effect(200, 200, rng=rng)
    >>> big < small          # more positives detect smaller gaps
    True
    """
    if min(n_a, n_b) < 2:
        return float("nan")
    if not 0 < baseline < 1:
        raise PowerError(f"baseline must lie in (0, 1), got {baseline}")
    rng = rng or np.random.default_rng()

    span = min(baseline, 1 - baseline) * 0.999

    def power_at(delta: float, direction: float) -> float:
        return simulate_power(
            n_a, n_b, baseline, baseline + direction * delta,
            alpha=alpha, replicates=replicates, rng=rng,
        )

    def search(direction: float) -> float:
        if power_at(span, direction) < target_power:
            return float("nan")
        low, high = 0.0, span
        for _ in range(max_iterations):
            if high - low < tolerance:
                break
            mid = (low + high) / 2
            if power_at(mid, direction) >= target_power:
                high = mid
            else:
                low = mid
        return float(high)

    up, down = search(1.0), search(-1.0)
    if np.isnan(up) or np.isnan(down):
        return float("nan")
    return max(up, down)


# --- Cell enumeration and evaluation ---


def mde_seed_stability(
    cells: pd.DataFrame,
    *,
    meaningful_effect: float,
    seeds: list[int] | range,
    baseline: float = 0.30,
    alpha: float = 0.05,
    target_power: float = 0.80,
    replicates: int = 20000,
    tolerance: float = 0.002,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How often each label's simulated MDE clears ``meaningful_effect`` across seeds.

    Descriptive only: it reports how sensitive a tier is to Monte Carlo error and
    changes no tier. Each label and seed gets its own generator, so a label's result
    does not depend on which other labels are evaluated, unlike the shared generator
    behind the headline tiers. ``cells`` needs ``label``, ``n_a`` and ``n_b``.

    Returns
    -------
    (per_seed, summary)
        ``per_seed`` has one row per label and seed. ``summary`` gives the share of
        seeds with an MDE at or below ``meaningful_effect``, the MDE quantiles, and
        the bisection resolution, since MDEs closer than it are indistinguishable.
    """
    missing = {"label", "n_a", "n_b"} - set(cells.columns)
    if missing:
        raise PowerError(f"cells lacks column(s) {sorted(missing)}")
    seeds = list(seeds)
    if not seeds:
        raise PowerError("at least one seed is required")
    rows = []
    for cell in cells.itertuples(index=False):
        for seed in seeds:
            mde = minimum_detectable_effect(
                int(cell.n_a), int(cell.n_b), baseline=baseline, alpha=alpha,
                target_power=target_power, replicates=replicates,
                rng=np.random.default_rng(seed), tolerance=tolerance)
            rows.append({"label": cell.label, "seed": seed, "n_a": int(cell.n_a),
                         "n_b": int(cell.n_b), "mde": mde,
                         "clears_meaningful_effect": bool(mde <= meaningful_effect)})
    per_seed = pd.DataFrame(rows)
    grouped = per_seed.groupby("label", sort=False)
    summary = pd.DataFrame({
        "n_a": grouped.n_a.first(), "n_b": grouped.n_b.first(),
        "seeds": grouped.size(),
        "share_clearing": grouped.clears_meaningful_effect.mean(),
        "mde_min": grouped.mde.min(), "mde_median": grouped.mde.median(),
        "mde_max": grouped.mde.max(),
    }).reset_index()
    for name, sign in (("up", 1.0), ("down", -1.0)):
        summary[f"closed_form_power_{name}"] = [
            closed_form_power(int(r.n_a), int(r.n_b), baseline,
                              baseline + sign * meaningful_effect, alpha=alpha)
            for r in summary.itertuples(index=False)]
    summary["closed_form_power_worse_direction"] = summary[
        ["closed_form_power_up", "closed_form_power_down"]].min(axis=1)
    summary["meaningful_effect"] = meaningful_effect
    summary["replicates"] = replicates
    summary["bisection_tolerance"] = tolerance
    summary["status"] = "descriptive; tiers unchanged"
    return per_seed, summary


def cell_positive_counts(
    cohort: pd.DataFrame,
    labels: list[str],
    *,
    site: str | None = None,
    exposure: str = "view",
    exposure_levels: tuple[str, str] = ("PA", "AP"),
    adjust_for: list[str] | None = None,
    age_threshold: int | None = None,
) -> pd.DataFrame:
    """Positive-patient counts for each inferential cell.

    One row per site x label, carrying the positive count in each arm of the
    acquisition contrast. These counts - not cohort size - determine what the
    comparison can detect.

    Why this is now one row per label rather than one per demographic subgroup: the
    exposure is acquisition, so the comparison uses a label's *whole* positive cohort
    split by view. The previous design compared demographic groups inside each view,
    which fragmented the same patients into cells of a few hundred and made the gate
    the binding constraint on the study. Age and sex enter as adjustment variables,
    and their distribution across the two arms is reported so a reader can see how far
    standardisation has to reach - but they no longer define separate cells.
    """
    if exposure not in cohort.columns:
        raise PowerError(f"cohort has no {exposure!r} column")
    adjust_for = adjust_for or []
    if "age_band" in adjust_for and "age_band" not in cohort.columns:
        cohort = add_age_band(cohort)
    if "age_group" in adjust_for and "age_group" not in cohort.columns:
        cohort = add_age_group(cohort, age_threshold or DEFAULT_AGE_THRESHOLD)
    site = site or (cohort["site"].iloc[0] if "site" in cohort.columns and len(cohort) else None)

    level_a, level_b = exposure_levels
    rows: list[dict] = []
    for label in labels:
        if label not in cohort.columns:
            continue
        positives = cohort[cohort[label] == 1]
        arm_a = positives[positives[exposure] == level_a]
        arm_b = positives[positives[exposure] == level_b]

        row = {
            "site": site,
            "label": label,
            "stratum": exposure,
            "level_a": level_a,
            "level_b": level_b,
            "n_a": len(arm_a),
            "n_b": len(arm_b),
        }

        for column in adjust_for:
            if column not in positives.columns:
                continue
            for level in sorted(positives[column].dropna().unique()):
                share_a = float((arm_a[column] == level).mean()) if len(arm_a) else float("nan")
                share_b = float((arm_b[column] == level).mean()) if len(arm_b) else float("nan")
                row[f"{column}={level}_in_{level_a}"] = round(share_a, 4)
                row[f"{column}={level}_in_{level_b}"] = round(share_b, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_cells(
    counts: pd.DataFrame,
    *,
    baseline: float = 0.30,
    alpha: float = 0.05,
    target_power: float = 0.80,
    replicates: int = 2000,
    meaningful_effect: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Attach a minimum detectable effect and a verdict to every cell.

    Parameters
    ----------
    counts
        Output of :func:`cell_positive_counts`.
    meaningful_effect
        The gap the study considers clinically meaningful. A cell is *powered* when
        its minimum detectable effect is no larger than this. The pre-specified value
        is ``analysis.power.meaningful_effect``; callers must pass it, because this
        default predates it.
    seed
        Fixes the simulation so the tier assignment is reproducible - the gate must
        return the same answer on every run.

    Returns
    -------
    DataFrame
        ``counts`` plus ``mde`` and ``powered``.
    """
    rng = np.random.default_rng(seed)
    out = counts.copy()
    mdes = [
        minimum_detectable_effect(
            int(row.n_a), int(row.n_b),
            baseline=baseline, alpha=alpha, target_power=target_power,
            replicates=replicates, rng=rng,
        )
        for row in counts.itertuples()
    ]
    out["mde"] = mdes
    out["powered"] = out["mde"].notna() & (out["mde"] <= meaningful_effect)
    return out


# --- Coarsening ladder and tier assignment ---


def apply_coarsening_ladder(
    cohorts: dict[str, pd.DataFrame],
    labels: list[str],
    ladder: list[str],
    *,
    exposure: str = "view",
    exposure_levels: tuple[str, str] = ("PA", "AP"),
    adjust_for: list[str] | None = None,
    age_threshold: int | None = None,
    inferential_sites: list[str] | None = None,
    **evaluate_kwargs,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Work down the pre-specified ladder until each label's comparison is powered.

    Two rungs remain:

    ``demote_label_to_exploratory``
        Keep the label but move it out of the primary corrected family.
    ``report_descriptively_only``
        Report counts and rates without inferential claims.

    ``inferential_sites`` restricts which cells can trigger a rung, and raises if the
    table contains none of them. With MIMIC-CXR as the only site this is a guard
    against a table assembled from the wrong cohort rather than a filter.

    The ladder is shorter than it was. Under the previous design it also pooled age
    bands, because the comparison ran inside demographic x view cells that could be
    coarsened. The exposure is now acquisition and the comparison uses a label's whole
    positive cohort, so there is no finer stratification left to collapse - a label is
    either powered for its AP-PA contrast or it is not. Age and sex enter as
    adjustment variables and no longer define cells that could be merged.

    Returns
    -------
    (table, applied)
        The evaluated table and which rung each label ended on.
    """
    known = {"demote_label_to_exploratory", "report_descriptively_only"}
    unknown = [rung for rung in ladder if rung not in known]
    if unknown:
        raise PowerError(
            f"unknown coarsening rung(s): {unknown}; expected {sorted(known)}. "
            "Stratum pooling is no longer a rung: the AP-PA comparison already uses "
            "each label's whole positive cohort, so there is nothing coarser to "
            "retreat to."
        )

    counts = pd.concat(
        [cell_positive_counts(df, labels, site=site, exposure=exposure,
                              exposure_levels=exposure_levels, adjust_for=adjust_for,
                              age_threshold=age_threshold)
         for site, df in cohorts.items()],
        ignore_index=True,
    )
    table = evaluate_cells(counts, **evaluate_kwargs)
    applied = {label: "none" for label in labels}

    gating = table
    if inferential_sites is not None:
        gating = table[table["site"].isin(inferential_sites)]
        if gating.empty:
            raise PowerError(
                f"no cells from inferential_sites={inferential_sites}; "
                f"available sites: {sorted(table['site'].unique())}"
            )

    failing = set(gating.loc[~gating["powered"], "label"])
    if not failing:
        return table, applied

    for label in failing:
        applied[label] = (
            "demote_label_to_exploratory"
            if "demote_label_to_exploratory" in ladder
            else "report_descriptively_only"
        )
    return table, applied


def assign_tiers(
    table: pd.DataFrame,
    labels: list[str],
    *,
    secondary_lane: list[str] | None = None,
    inferential_sites: list[str] | None = None,
) -> pd.DataFrame:
    """Assign each label to primary, exploratory, or descriptive.

    ``primary``
        Every cell powered. Enters the Holm-corrected family.
    ``exploratory``
        Some but not all cells powered. Benjamini-Hochberg corrected, and reported
        as exploratory.
    ``descriptive``
        No powered cells. Counts and rates only, no inferential claim.

    Labels in ``secondary_lane`` (No Finding) are never primary regardless of power:
    their error semantics invert, so they cannot sit in a corrected family beside
    disease labels.

    ``inferential_sites`` restricts the tier decision to the sites carrying the
    study's inferential claims, and raises if none of them appear. The study runs on
    MIMIC-CXR alone, so this is now a guard rather than a filter: it fails loudly if
    a table is ever assembled from something other than the inferential cohort.

    Returns
    -------
    DataFrame
        One row per label with cell counts, the worst and median detectable effect,
        and the assigned tier.
    """
    secondary = set(secondary_lane or [])
    gating = table
    if inferential_sites is not None:
        gating = table[table["site"].isin(inferential_sites)]
        if gating.empty:
            raise PowerError(
                f"no cells from inferential_sites={inferential_sites}; "
                f"available sites: {sorted(table['site'].unique())}"
            )

    rows: list[dict] = []
    for label in labels:
        cells = gating[gating["label"] == label]
        all_cells = table[table["label"] == label]
        if cells.empty:
            rows.append({"label": label, "n_cells": 0, "n_gating_cells": 0,
                         "n_powered": 0, "worst_mde": float("nan"),
                         "median_mde": float("nan"), "tier": "descriptive",
                         "reason": "no cells"})
            continue

        powered = cells["powered"]

        if powered.all():
            tier, reason = "primary", "all cells powered"
        elif powered.any():
            tier = "exploratory"
            reason = f"powered in {int(powered.sum())}/{len(powered)} cells"
        else:
            tier, reason = "descriptive", "no powered cells"

        if label in secondary and tier == "primary":
            tier, reason = "exploratory", "secondary lane: inverted error semantics"

        rows.append({
            "label": label,
            "n_cells": len(all_cells),
            "n_gating_cells": len(cells),
            "n_powered": int(powered.sum()),
            "worst_mde": float(cells["mde"].max(skipna=True)),
            "median_mde": float(cells["mde"].median(skipna=True)),
            "tier": tier,
            "reason": reason,
        })
    order = {"primary": 0, "exploratory": 1, "descriptive": 2}
    return (
        pd.DataFrame(rows)
        .assign(_o=lambda d: d["tier"].map(order))
        .sort_values(["_o", "label"])
        .drop(columns="_o")
        .reset_index(drop=True)
    )
