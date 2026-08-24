# Preregistered Analysis Plan — patient-or-xray

**Status: DRAFT — not yet frozen.**
This file is finalized in notebook 04 and git-tagged `v1.0-prereg`
*before* any test-set analysis. Sections to be completed:

- Primary research question and the three pre-specified outcomes
  (attenuation / amplification / independence)
- Cohort definition and exclusions
- Label tier assignment (primary / exploratory / secondary) and the power rule
- ~~Demographic groups and age bins~~ — see "Age variables and adjustment strata" below
- Primary fairness endpoint and secondary endpoints
- Threshold selection rule (primary and sensitivity)
- ~~Standardization reference distribution~~ — reference mix still to be specified;
  the strata it is taken over are fixed below
- Interaction model specification
- Calibration strategy
- Multiple-comparison procedure
- Coarsening ladder for underpowered cells
- Sensitivity analyses

## Age variables and adjustment strata

The study uses three distinct age variables. They are not interchangeable, and
earlier drafts of `config/study_config.yaml` conflated them.

| Variable | Definition | Source | Role |
| --- | --- | --- | --- |
| `age_band` | Four bands, edges `[18, 40, 60, 80, 121]`, labels `18-39 / 40-59 / 60-79 / 80+` | `analysis.positivity.age_bands` | **Adjustment variable** for the primary endpoint |
| `age_bin` | Same four bands, from `demographics.age_bins` | `demographics.age_bins` | Cohort description and split stratification |
| `age_group` | Binary split at age 65 (`<65` / `>=65`) | `demographics.primary_age_threshold` | Supplementary demographic lane only |

`age_band` and `age_bin` currently share identical edges and labels but are
derived by separate code paths (`pxr.stats.fairness.add_age_band` vs
`pxr.data.cohort._assign_age_bin`) from separate config keys. Keep both in mind
when editing either.

**Pre-specified adjustment set: `[age_band, sex]`.**

This one set is used in all three places, and `pxr.config` rejects any config in
which they disagree:

- `analysis.adjust_for` — the adjustment set for the primary endpoint
- `analysis.standardization.strata` — the strata direct standardisation averages over
- `analysis.positivity.strata` — the strata the positivity gate checks cell counts in

Requiring the three to match is deliberate. Standardising over strata that the
positivity gate never checked would let the estimator reweight cells with no
support, and adjusting for a variable the standardisation ignores would leave the
adjusted and standardised gaps answering different questions.

`age_group` (binary, ≥65) is **not** an adjustment variable. It defines a
supplementary contrast only, reported via `SUPPLEMENTARY_CONTRASTS` in
notebook 09, and it carries no confirmatory claim.
