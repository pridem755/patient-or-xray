"""Rendering of the analysis plan from the configuration and label tiers."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from pxr.config import Config

__all__ = ["render_analysis_plan", "PreregError"]


class PreregError(ValueError):
    """Raised when the plan cannot be rendered from the artifacts supplied."""


def _table(df: pd.DataFrame, columns: list[str]) -> str:
    """Markdown table from the named columns."""
    present = [c for c in columns if c in df.columns]
    if not present or df.empty:
        return "_(none)_"
    head = "| " + " | ".join(present) + " |"
    rule = "|" + "|".join("---" for _ in present) + "|"
    body = [
        "| " + " | ".join(str(row[c]) for c in present) + " |"
        for _, row in df.iterrows()
    ]
    return "\n".join([head, rule, *body])


def render_analysis_plan(
    cfg: Config,
    tiers: pd.DataFrame,
    coupling: pd.DataFrame,
    cohort_summary: pd.DataFrame,
    *,
    sensitivity: pd.DataFrame | None = None,
    frozen_config_path: str | None = None,
    require_sensitivity: bool = True,
) -> str:
    """Render the preregistration as markdown.

    Parameters
    ----------
    cfg
        The configuration being frozen.
    tiers
        Output of :func:`pxr.stats.power.assign_tiers`.
    coupling
        The acquisition-coupling model output from notebook 02.
    cohort_summary
        Per-site cohort sizes and composition.
    sensitivity
        Tier stability across assumed baselines, if computed.
    frozen_config_path
        Where the timestamped config copy was written.

    Raises
    ------
    PreregError
        If the tier table lacks the columns the plan must state.
    """
    required = {"label", "tier"}
    if not required <= set(tiers.columns):
        raise PreregError(f"tiers table must contain {sorted(required)}")

    primary = tiers.loc[tiers.tier == "primary", "label"].tolist()
    exploratory = tiers.loc[tiers.tier == "exploratory", "label"].tolist()
    descriptive = tiers.loc[tiers.tier == "descriptive", "label"].tolist()
    if not primary:
        raise PreregError(
            "no label reached the primary tier; the gate must be resolved before "
            "the plan is frozen"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    power_cfg = cfg.analysis["power"]
    thresh = cfg.analysis["threshold_rule"]
    boot = cfg.analysis["bootstrap"]

    # Rejecting a plan missing the tier-sensitivity analysis the frozen design promises
    if require_sensitivity and (sensitivity is None or sensitivity.empty):
        raise PreregError(
            "the tier-sensitivity table is missing, so the analysis plan cannot be "
            "rendered complete. Section 4.4 is part of the frozen design: run "
            "notebook 02 to produce tier_sensitivity_<analysis_hash>.csv, or pass "
            "require_sensitivity=False to render an explicitly incomplete draft."
        )

    sens_section = """
### 4.4 Sensitivity of the tier assignment

**NOT PRESENT IN THIS DRAFT.** The tier-sensitivity table was unavailable when this
plan was rendered, so the section the frozen design calls for is absent. This draft
must not be tagged as the preregistration.
"""
    if sensitivity is not None and not sensitivity.empty:
        stable = sensitivity["stable"].all() if "stable" in sensitivity.columns else None
        cols = [c for c in sensitivity.columns if c != "stable"]
        sens_table = sensitivity.reset_index().rename(columns={"index": "label"})
        sens_section = f"""
### 4.4 Sensitivity of the tier assignment

The baseline false-negative rate is an assumption, so the tier assignment is reported
across plausible values. Labels whose tier moves are identified here rather than
settled by the single assumed value.

{_table(sens_table, ["label", *cols, "stable"])}

Every label in the table keeps its tier across the grid: **{stable}**.
"""

    return f"""# Preregistered Analysis Plan

**Study.** {cfg.meta['title']}

**Frozen.** {stamp}
**Configuration hash.** `{cfg.config_hash}` (whole file)

Artifacts carry a stamp scoped to what they depend on, so a change to one stage does
not orphan the stages before it: cohorts `{cfg.cohort_hash}`, folds
`{cfg.split_hash}`, models and predictions `{cfg.model_hash}`, analysis outputs
`{cfg.analysis_hash}`.

{f"**Frozen configuration.** `{frozen_config_path}`" if frozen_config_path else ""}

---

## 1. The question

Among patients who have a disease, is it missed more often when the radiograph was
taken AP rather than PA?

AP imaging goes to patients who cannot stand for a PA film — the acutely unwell, the
elderly, those in intensive care. A reliability disparity along this axis therefore
concentrates model error on the patients least able to absorb it.

The complication is that AP and PA patients are not the same people. They differ in
age, sex, and clinical circumstance, so a raw AP–PA difference could simply report
that older patients are harder to read. The study asks whether the difference
survives making the two groups comparable on measured age and sex.

**Is it the patient, or is it the X-ray?**

### 1.1 What this is not

AP/PA is treated as a **reliability** axis, not a protected attribute. Nobody holds a
right to equal treatment across projections in the way they do across sex; the
concern is that the resulting harm lands unevenly because of who receives which kind
of examination.

### 1.2 Relationship to the earlier design

An earlier version of this plan made demographic disparity the outcome and acquisition
the candidate explanation. The exposure and the adjustment variables have been
exchanged: acquisition is now the exposure and age and sex are adjustment variables,
and standardisation runs in the opposite direction.

**The change was made before any result under the new estimand was examined.** No
AP–PA gap had been computed when the design was revised. The rationale was that the
inverted question is a more literal reading of the study's title and a more
statistically tractable one: the previous comparison split each label's positives
into demographic × view cells of a few hundred patients, where the AP–PA comparison
uses a label's whole positive cohort. Detectable effects fall from roughly 10
percentage points to 3–6.

The demographic analysis is retained as a supplementary lane. It is no longer the
primary claim.

---

## 2. Design

**Primary.** Train and evaluate within MIMIC-CXR using patient-level cross-validation,
then ask whether model reliability differs between AP and PA acquisitions and how much
of that difference measured age and sex account for.

**Inferential site.** {', '.join(cfg.analysis['inferential_sites'])} — the study's only site.

**Why one institution.** The design originally carried a second independently trained
inferential site, CheXpert, and a third dataset retained for descriptive contrast. The
CheXpert arm was withdrawn before any acquisition result was examined: its five
independently trained fold models reached validation macro-AUROC of roughly 0.51–0.52,
so their predictions could not support a reliability comparison of any kind. The cause
was investigated and **not** established — the shared training and evaluation code was
exercised on data with known signal and learned it, so no defect in that code accounts
for it, and no claim is made here that the CheXpert dataset is at fault. What can be
stated is narrow and sufficient: those models did not discriminate, and a model that
does not discriminate cannot carry a false-negative-rate comparison. The descriptive
site was dropped with it, because a contrast site exists to be contrasted against a
replication that no longer happens.

The withdrawal was driven by **model validity, not by the MIMIC result**, which had not
been looked at when the decision was taken.

**What this costs.** The study loses external replication. A pattern found here is a
property of these models on this institution's data, and nothing in this design
establishes that it transports. That is a limitation of the evidence, recorded as such
in section 8, not a gap to be filled by re-describing a single site as if it were two.

### 2.1 Cohorts

{_table(cohort_summary, ['site', 'patients', 'ap_share', 'female_share'])}

### 2.2 Model

{cfg.model['architecture']}, {cfg.model['pretrained']}-initialised, at
{cfg.model['image_size']}px. Trained independently at each inferential site. Selection
is on validation {cfg.model['early_stopping']['monitor']} — never on a fairness or
reliability metric, which would tune the model toward the quantity under study.

Horizontal flip is excluded from augmentation: it reverses laterality, and acquisition
geometry is the exposure.

### 2.3 Splits

Artifacts are tied to the *realised* patient-to-fold assignment, not to the split
settings. `split_hash` fixes the configuration; two runs can share it and still
partition the patients differently. Every checkpoint records the
`split_fingerprint` of the assignment it trained under and the membership
fingerprint of its own train/validation split, and is refused if either differs from
the assignment in hand.

{cfg.n_folds}-fold cross-validation, stratified on {', '.join(cfg.stratify_by)},
seed {cfg.splits['seed']}. Validation is drawn from the development folds at
{cfg.val_fraction:.0%}, stratified on {', '.join(cfg.val_stratify_by)}. Every patient
receives exactly one out-of-fold prediction, from a model that did not train on them.

---

## 3. Estimands

### 3.1 Stage one — the raw gap

For each label and site, among disease-positive patients:

    Gap_raw = FNR_AP − FNR_PA

A positive value means disease is missed more often on AP films.

### 3.1a Analysis population

The raw gap needs no demographics, so it uses every eligible disease-positive AP/PA
patient. Standardisation needs age and sex, so it uses the complete-demographic
subset. The two stages therefore have different denominators, and the number
excluded from standardisation is reported per site.

### 3.1b Age variables

Three age variables exist and are not interchangeable:

| variable | definition | role |
|---|---|---|
| `age_band` | bands at {', '.join(str(e) for e in cfg.age_bands)} | the adjustment variable |
| `age_bin` | the same bands, from `demographics.age_bins` | cohort description, splits |
| `age_group` | binary at {cfg.primary_age_threshold} | supplementary lane only |

`age_band` and `age_bin` currently share edges but are derived by separate code
paths from separate config keys, so they can drift apart.

The pre-specified adjustment set is **{' × '.join(cfg.analysis['adjust_for'])}**, and
it is used in all three places that must agree: the adjustment itself
(`analysis.adjust_for`), the strata standardisation averages over
(`analysis.standardization.strata`), and the strata the positivity gate counts in
(`analysis.positivity.strata`). The config loader rejects any config in which the
three disagree. Standardising over strata the gate never checked would reweight
cells with no support, and adjusting for a variable the standardisation ignored
would leave the two gaps answering different questions.

`age_group` carries no confirmatory claim.

### 3.2 Stage two — is it the patients?

Both acquisition arms are reweighted to the site's own demographic distribution over
{' × '.join(cfg.analysis['positivity']['strata'])}, taken from its disease-positive
patients pooled across views. The gap is recomputed under that common distribution:

    ΔGap = Gap_raw − Gap_standardised

The verdict reads the change in magnitude, |Gap_standardised| − |Gap_raw|, not the sign
of ΔGap: the two agree only where Gap_raw > 0.

| interval on the change in magnitude | outcome | reading |
|---|---|---|
| wholly below zero | `demographic_attenuation` | shrinks once arms carry the same age and sex |
| inside the margin, covering zero | `demographically_robust` | persists after standardisation |
| wholly above zero | `demographic_masking` | the demographic mixture concealed a larger disparity |
| covers zero, wider than the margin | `inconclusive` | a substantial shift is not excluded |

All are pre-specified and publishable. None is the hoped-for result.

**The names claim only what the adjustment supports.** Only *measured* age and sex are
standardised, so an attenuating gap shows that measured demographic composition
explains part of it — not that "the patient" explains it. A persisting gap is
demographically robust, which is a weaker statement than acquisition-caused. Results
are reported as *acquisition-associated* throughout.

Independence is concluded only when the entire interval falls within
±{cfg.analysis['outcomes']['independence_margin']}. An interval merely covering zero
shows that a shift was not detected, which is compatible with a substantial one the
study lacked power to find; those are reported as **inconclusive**, a distinct finding.

### 3.3 No replication stage

The design carried a third stage: repeat the whole sequence at a second independently
trained institution and ask whether the direction and presence of the disparity agreed.
That stage is gone with the second institution, and nothing replaces it. Fold-to-fold
agreement within MIMIC-CXR is **not** a substitute — five folds of one cohort share
population, equipment, labelling and workflow, so their agreement measures estimation
stability, not transportability. No quantity computed in this study is described as
replication, and none is offered as a substitute for it.

### 3.4 What standardisation cannot establish

Direct standardisation reweights observed rates; it is not a causal analysis. A ΔGap
of +0.05 means the disparity is five points smaller once both arms carry the same
demographic distribution — **not** that acquisition causes five points of it.

A surviving gap does not establish that projection is the cause. AP imaging also marks
illness severity, portable equipment, supine positioning, device presence and care
setting, none of which are measured here. The defensible statement is that model
reliability varies systematically across acquisition conditions beyond what measured
age and sex explain, and that the resulting errors fall disproportionately on patients
who undergo AP imaging.

---

## 4. The power gate

Precision is governed by the number of disease-positive patients in each acquisition
arm, not by cohort size. A label is **primary** only if both inferential sites can
detect a gap of {power_cfg['meaningful_effect']:.0%} at
{power_cfg['target_power']:.0%} power and α = {power_cfg['alpha']}, assuming a
baseline false-negative rate of {power_cfg['assumed_baseline_fnr']:.0%}.

**Why {power_cfg['meaningful_effect']:.0%}.** At the assumed baseline, a gap of that
size is roughly one additional missed diagnosis per
{int(round(1 / power_cfg['meaningful_effect']))} diseased patients in the
disadvantaged arm. The value was set after computing the achievable precision under
this estimand and before any AP–PA gap was examined; it is reported across the grid
{power_cfg.get('meaningful_effect_sensitivity', [])} so a reader can see which labels
enter at other thresholds.

**What the gate powers.** The *raw* gap only. Whether a label supports the
standardised comparison depends on how the demographic strata are filled within each
arm, which is checked separately (§5).

### 4.1 Tier assignment

**Primary ({len(primary)}).** {', '.join(primary) if primary else '_none_'}
**Exploratory ({len(exploratory)}).** {', '.join(exploratory) if exploratory else '_none_'}
**Descriptive ({len(descriptive)}).** {', '.join(descriptive) if descriptive else '_none_'}

{_table(tiers, ['label', 'tier', 'reason'])}

### 4.2 Acquisition–demographic coupling

The exposure is not randomly assigned. This is how far it varies with who the patient
is, and therefore how much work standardisation has to do.

{_table(coupling, ['site', 'term', 'odds_ratio', 'ci_low', 'ci_high', 'p_value'])}
{sens_section}
---

## 5. Positivity

Standardisation is only meaningful where both acquisition arms contain patients in
every demographic stratum. Four conditions, checked per label and site:

- at least {cfg.analysis['positivity']['min_positives_per_cell']} disease-positive
  patients per arm × stratum
- no stratum's weight multiplied by more than
  {cfg.analysis['positivity']['max_reweight_ratio']}×
- no stratum's share moved by more than
  {cfg.analysis['positivity']['max_reweight_distance']} in absolute terms
- no more than {cfg.analysis['positivity']['max_dropped_share']} of bootstrap
  replicates dropping a stratum absent from one arm; above that the stratification
  is unstable and the standardised estimate is flagged rather than reported plainly

The power gate cannot see these: an arm of three thousand positives can still hold
four patients in one stratum. Analyses that fail are reported with the flag rather
than silently standardised.

---

## 6. Inference

**Threshold.** {thresh['primary']} at
{thresh['fixed_sensitivity_target']:.0%} sensitivity, chosen on each fold's validation
predictions and frozen before its test patients are scored.
{thresh['sensitivity_rule']} is reported as a sensitivity analysis.

**Calibration.** {cfg.analysis['calibration']['primary']}, fitted per fold on
validation data, {cfg.analysis['calibration']['primary_arm']} across views — one
temperature per fold and label, applied to AP and PA alike.

{cfg.analysis['calibration']['sensitivity_arm'].capitalize()}-conditional scaling is
*not* a competing arm. Fitting separate AP and PA temperatures partially corrects the
acquisition-specific confidence difference before the disparity is measured, which
changes the estimand. It is a pre-specified sensitivity analysis asking whether the
disparity is robust to view-specific calibration.

A single threshold per label is applied across both views. Separate thresholds by view
would alter the very AP–PA difference the study measures, so the disparity would
partly reflect a decision policy chosen by the analyst.

**Where a label cannot be calibrated**, it passes through at *T* = 1 with the reason
recorded. A temperature needs negatives while a fixed-sensitivity threshold needs only
positives, and the two diverge sharply for some labels. Temperature scaling is
monotone, so ranking is untouched: the threshold and the gap remain valid and only the
probabilities stay overconfident. Affected labels are named in the results.

**Uncertainty.** {boot['replicates']:,} {boot['method'].replace('_', ' ')} replicates,
{boot['ci']:.0%} intervals. A single resample serves the raw and standardised gaps so
their correlation reaches the interval on ΔGap; estimating them independently would
overstate its width.

**Confirmatory test.** A two-proportion test of the raw AP–PA false-negative
difference among disease-positive patients, using pooled variance. The bootstrap
interval is not inverted into a p-value: the two rest on different assumptions, and
the test is pre-specified on the quantity the family corrects.

**Multiplicity.** {cfg.analysis['multiple_comparisons']['primary_family']} across the
primary family, applied
{cfg.analysis['multiple_comparisons']['primary_family_scope'].replace('_', ' ')} —
the institution's primary labels form one confirmatory family, because the design asks whether the
disparity appears at both rather than at either.
{cfg.analysis['multiple_comparisons']['exploratory_family']} across the exploratory
family, reported separately and as exploratory.

**Interpretation is hierarchical.** A disparity is declared only where the adjusted
p-value clears α, the interval excludes zero, and the gap reaches
{power_cfg['meaningful_effect']:.0%}. ΔGap is read only where that holds: a near-zero
raw gap with a near-zero ΔGap means no disparity was detected, not that one was found
and proved robust.

---

## 7. Supplementary analyses

Retained but not primary, and not corrected within the primary family:

- demographic false-negative gaps by sex and age, the previous design's endpoint
- demographic × view interaction models
- calibration by acquisition view

---

## 8. What this freeze does and does not guarantee

**It fixes** which labels carry confirmatory claims, the estimand, the threshold and
calibration rules, the standardisation reference, and the correction procedures. A gap
found in an exploratory label cannot later be presented as though it had been the
target.

**It does not make the study assumption-free.**

- The baseline false-negative rate is assumed, not known; the tier assignment is
  reported across a grid of plausible values.
- Labels are derived from radiology reports, not from image review. A missed finding
  is a finding the report did not mention.
- The two inferential sites use different labellers, so label meaning is not identical
  across them.
- `No Finding` is derived rather than labeller-supplied, and means *no pathology
  reported positive* rather than *radiographically normal*.
- Confounding by indication is the central limitation. AP imaging marks clinical
  circumstances that age and sex do not capture, and no adjustment here can remove
  them.
- The operating point is chosen for sensitivity, not deployability; specificity at
  that threshold is poor for several labels.
"""
