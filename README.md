# Patient or X-Ray?

## Acquisition-Associated Reliability Disparities in Chest X-Ray AI Using MIMIC-CXR

`patient-or-xray` is a reproducible machine-learning research pipeline for studying whether chest X-ray AI models exhibit different missed-diagnosis reliability across **AP and PA radiographic acquisition conditions**, and whether those differences persist after accounting for measured differences in patient age and sex.

The project is designed around a simple question:

> **Among patients who have a disease, is that disease missed more often by the model when the chest radiograph was acquired AP rather than PA—and does that difference remain after making the two groups comparable on measured age and sex?**

The study uses **MIMIC-CXR alone**. It is a single-institution analysis: strong internally, and explicitly not a claim about how the finding transports elsewhere.

An earlier design carried a second independently trained inferential dataset and a third for descriptive contrast. That arm was withdrawn before any acquisition result was examined, because its models did not discriminate well enough to carry a reliability comparison. See [Why one institution](#why-one-institution).

---

## Getting Started

### Requirements

| Need | Detail |
| ---- | ------ |
| Python | 3.10 or newer is declared; CI uses 3.11, and the last full local run used 3.14 |
| Software tests | CPU only; no dataset, Drive account or GPU |
| Notebooks 01-04 | The study data below; no GPU |
| Notebooks 05 and 06 | The `train` extra; a GPU is strongly recommended |
| Notebook 07 | The `train` extra, because it loads every checkpoint to verify it; no GPU |
| Notebook 08 | A GPU, unless `posthoc.rescore_patients_per_fold` is `0` |

### Install

```bash
git clone https://github.com/pridem755/patient-or-xray.git
cd patient-or-xray
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,train]"
python -m pytest -q
python -m ruff check .
```

The repository is private, so cloning needs an account with access. Each notebook's first cell clones it in Colab, which needs the same access.

Run commands from the repository root: `config/study_config.yaml` is resolved relative to it.

To run notebooks locally, also install `pip install -e ".[notebooks]"`, then start Jupyter so the kernel opens in `notebooks/`.

On Windows, clone to a short path. torch installs deeply nested files, and `pip install` fails with `No such file or directory` if the path passes the 260-character limit and long paths are not enabled.

### Tested versions

Dependencies are unpinned apart from `torch>=2.3`, which the training code requires. The test suite last passed from a clean install on Python 3.14.0, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0, pyarrow 26.0.1 and torch 2.15.0; `requirements-tested.txt` lists the full set. Colab carries different versions, and a local pass does not prove a Colab pass. The versions behind the manuscript were not recorded. Notebook 07 now writes `run_environment_*.csv` beside its results, so later runs record their own.

### Data access

MIMIC-CXR and MIMIC-IV require a credentialed PhysioNet account, completed human-subjects training and a signed data use agreement. No patient data is stored in this repository, and none should be committed.

Place the following under the artifact root, which is `paths.drive_root`:

| Path | Contents | Source |
| ---- | -------- | ------ |
| `data/metadata/mimic-cxr/mimic-cxr-2.0.0-metadata.csv` | Image records, decompressed | MIMIC-CXR-JPG |
| `data/metadata/mimic-cxr/mimic-cxr-2.0.0-chexpert.csv` | Study labels, decompressed | MIMIC-CXR-JPG |
| `data/metadata/mimic-cxr/patients.csv` | Age and sex, decompressed | MIMIC-IV |
| `data/manifests/mimic-cxr_manifest.txt` | One held image name per line | Prepared upstream |
| `data/raw_zips/mimic_images.zip` | 8-bit single-channel 224x224 images, one per patient. Needed only to build a missing image cache | Prepared upstream |
| `data/image_cache/mimic-cxr/` | `shard_*.npy`, `index.parquet` and `manifest.json` | Written by notebook 04 |

**Known gap.** This repository does not contain the step that selects one image per patient, resizes it and writes the archive and manifest. Notebook 01 refuses a patient with more than one retained image, and notebook 04 refuses any other image size, so a researcher starting from PhysioNet must reproduce that step before notebook 01 will run. The rule that chose each patient's image is not recorded here, so a rebuilt cohort may differ from the study's.

**Running from an existing cache.** Notebooks 04, 05, 06 and 08 run from the image cache alone, so the archive can be absent. Notebook 04 checks the cache against the cohort, folds and preprocessing settings, re-hashes every image and never replaces it unless `ALLOW_CACHE_REBUILD = True`. Only a different cohort or image size needs the original images.

### Configuring paths

Paths are set in `config/study_config.yaml`, never in source code. To run somewhere else, set environment variables rather than editing the tracked file:

| Variable | Overrides | Purpose |
| -------- | --------- | ------- |
| `PXR_DRIVE_ROOT` | `paths.drive_root` | Folder holding `data/`, `models/` and `outputs/` |
| `PXR_LOCAL_SCRATCH` | `paths.local_scratch` | Fast local disk for archives and the image cache |
| `PXR_REPO` | Notebook setup cell | The checkout, when the kernel does not start in `notebooks/` |

Neither path variable moves a configuration hash, so saved artifacts stay reachable. Notebooks stop with an explanation if the artifact root does not exist, rather than writing to a disk that will not survive the session.

### Execution modes

Choose the cheapest mode that answers your question.

| Mode | Needs | Run | Cost |
| ---- | ----- | --- | ---- |
| Read saved results | `outputs/posthoc/` | Open the tables; no code | None |
| Regenerate statistics | `decisions_*`, `oof_*`, `val_*`, `label_tiers_*`, checkpoints, cohort, folds | 09, then 11 with `rescore_patients_per_fold: 0` | CPU, minutes |
| Verify scores against checkpoints | As above, plus the image cache | 11 with rescoring on | One sample per fold on GPU |
| Inference from existing checkpoints | Checkpoints, cohort, folds, image cache | 06 with `ALLOW_TRAINING = False`, then 08 and 09 | One inference pass per fold |
| Full training | Everything in Data access | 02 through 09, with `ALLOW_TRAINING = True` in 06 | GPU hours |

Notebook 05 stops rather than training when a checkpoint is absent, so a wrong path cannot start a run by accident. Set `ALLOW_TRAINING = True` only to train deliberately.

`posthoc.source_hashes` points notebooks 07 and 08 at artifacts written under older hashes. Regeneration order after a configuration change is 01, 02, 03, `scripts/restamp_checkpoints.py`, 05 (inference only), 06, 07.

### Notebooks

Run them in order from a fresh kernel. Notebook numbers 01, 07 and 10 are unused.

| Notebook | Purpose | Main outputs |
| -------- | ------- | ------------ |
| `01_build_cohorts` | Build and validate the cohort | `data/cohorts/cohort_*`, `flow_*`, `audit_*` |
| `02_power_gate` | Assign analysis tiers | `outputs/analysis/cell_power_*`, `label_tiers_*`, `acquisition_coupling_*`, `tier_sensitivity_*` |
| `03_freeze_prereg` | Freeze the config, assign folds, render the plan | `data/splits/folds_*`, `fingerprints_*`, `outputs/analysis/study_config_*`, `analysis_plan_*` |
| `04_cache_images` | Pack the image cache | `data/image_cache/mimic-cxr/` |
| `05_train` | Train and score held-out folds | `models/*.pt`, `outputs/scores/oof_*` |
| `06_calibrate_and_threshold` | Fit calibration and thresholds | `outputs/scores/val_*`, `decisions_*`, `outputs/calibration/` |
| `07_primary_analysis` | Primary AP-PA analysis | `outputs/posthoc/acquisition_gaps_*`, `run_environment_*` and related tables |
| `08_posthoc_analyses` | Verify artifacts and run post hoc analyses | `outputs/posthoc/` |

Hash-stamped names mean a table from an older configuration is never mistaken for a current one. Read `acquisition_gaps_*`, column `reading`, for the conclusion on each label; it applies the interpretation hierarchy described below.

### Reproducing the manuscript

The study artifacts are derived from credentialed MIMIC-CXR data and are not distributed with this repository. With access to them, the manuscript's tables are regenerated without retraining:

1. Use a GPU runtime, since notebook 08 re-scores a sample of patients from each checkpoint.
2. Read the hashes in the filenames under `outputs/scores/`, and set `posthoc.source_hashes` if they differ from the current ones.
3. Confirm `data/metadata/mimic-cxr-2.0.0-chexpert.csv` is present; notebook 08 reads it for the label-status table.
4. Run notebook 07, then notebook 08. Do not rerun notebooks 01 to 06. Both write only to `outputs/posthoc/`; rename that folder first to keep an earlier run.
5. Accept the run only if `numerical_comparison.csv` matches on every row, `primary_decision_flips_*` sums to zero, `rescore_check_*` stays within `posthoc.rescore_tolerance`, notebook 08's digest check passes and `label_status_checks_*` reports `consistent_with_cohort`. Investigate any mismatch before reading the results.

The rescoring tolerance allows for half-precision inference on GPU, which is not bit-reproducible. It confirms that saved scores come from the checkpoints; it does not govern decisions. Every analysed decision comes from the saved scores, and notebook 08 compares rebuilt decisions with the saved ones at zero tolerance.

| Manuscript item | Source | Written by | Columns |
| --------------- | ------ | ---------- | ------- |
| Table 2 | `data/cohorts/flow_*`, `cohort_*` | 01 | Flow steps; `view`, `sex`, `age` |
| Table 3 | `outputs/analysis/cell_power_*`, `label_tiers_*` | 02 | `n_a` (PA), `n_b` (AP), `mde`, `tier` |
| Table 4 | `outputs/analysis/acquisition_coupling_*` | 02 | `odds_ratio`, `ci_low`, `ci_high`, `p_value` |
| Tables 5, 6, 7 | `config/study_config.yaml` | Not generated | `model`, `analysis` |
| Table 8 | `outputs/posthoc/acquisition_gaps_*` | 07 | `fnr_PA`, `fnr_AP`, `gap_raw`, `raw_ci_*`, `gap_standardised`, `magnitude_change`, `magnitude_ci_*` |
| Holm p-values and verdicts | `acquisition_gaps_*` | 07 | `p_adjusted`, `verdict`, `within_margin`, `reading` |
| Figure 2 | `outputs/posthoc/figure_2_gaps_*.png`; also displayed by notebook 07 cell 13 | 08 | Raw (Wald) and standardised (bootstrap) gaps with intervals |
| No Finding | `acquisition_gaps_*` | 07 | Row with `tier` of `exploratory` |
| Macro-AUROC | `outputs/posthoc/model_discrimination_*` | 08 | Pooled out-of-fold and fold-mean definitions; the manuscript's 0.8307 is not yet matched to either |

`raw_ci_*` is a Wald interval from `two_proportion_test`. Bootstrap intervals use `splits.seed`, recorded as `bootstrap_seed`. Saved bootstrap intervals reproduce only from the same rows in the same order, so do not re-sort `decisions_*`.

### Troubleshooting

| Message | Cause | Fix |
| ------- | ----- | --- |
| `artifact root ... does not exist` | Drive not mounted, wrong Google account, or wrong path | Mount Drive, or set `PXR_DRIVE_ROOT` |
| `no checkout at ...` | The clone failed, or the kernel started elsewhere | Check repository access, or set `PXR_REPO` |
| `checkpoint(s) absent` or `no checkpoint at` | Wrong artifact root, or models were never trained | Check `paths.drive_root`; set `ALLOW_TRAINING = True` only to train |
| `no image manifest at ...` | Source data is not in place, or the artifact root is wrong | See Data access, including the known gap |
| `no usable processed cache at ...` | Both the image cache and the raw archive are missing | Restore `data/image_cache/`, or check the artifact root |
| `existing cache left untouched` | The cache failed a check and was not rebuilt | Read the reason that follows. Keep the cache unless you hold the raw archive |
| `cache was built under config` | The cohort hash moved since the cache was built | If the cohort is unchanged, set `posthoc.source_hashes.cohort` to the cache's value; the cohort fingerprint is still checked |
| `cache was built for a different cohort` | The image list differs from the cache | Use the original cohort. A changed cohort needs the original images |
| `FileNotFoundError` naming a stamped file | The file was written under different hashes | Set `posthoc.source_hashes`, or regenerate from the named notebook |
| `trained under fold mapping` or `folds match but` | The partition changed since training | Restore the partition, or retrain that fold. Do not restamp |
| `trained on cohort ...` | The cohort stamp moved | Run `scripts/restamp_checkpoints.py --dry-run` |
| `could not be read as a checkpoint` | Truncated file, or one holding more than tensors and plain values | Treat it as damaged or untrusted; restore or retrain |
| `stopped while writing` or `are damaged` | Notebook 06 was interrupted while writing | Set `RECOVER_PARTIAL_RUN = True` to move those outputs aside and write them again |
| `whole but differ from this run` | Saved notebook 06 outputs do not match a fresh calculation | Read the listed differences. If the saved files are outdated, set `OVERWRITE_DERIVED_OUTPUTS = True`, then rerun notebooks 07 and 08 |
| `[uncalibrated: ...]` in notebook 06 | Too few explicit negatives for a label | Expected for some labels; the label stays at `T = 1` |
| `No module named 'torch'` | The `train` extra is not installed | `pip install -e ".[train]"` |

---

## Research Motivation

Chest X-ray AI performance is usually summarized across an entire dataset. Aggregate performance, however, can conceal systematic differences in reliability across the conditions under which images are acquired.

AP and PA chest radiographs are not interchangeable clinical populations. AP imaging is disproportionately associated with patients who cannot undergo conventional upright PA imaging, including patients who are acutely unwell, less mobile, receiving intensive care, or undergoing portable bedside imaging.

If a model misses disease more frequently on AP radiographs, its errors may therefore become concentrated within a clinically important patient population.

At the same time, AP and PA populations differ in patient characteristics. AP patients may, for example, have a different age or sex distribution from PA patients. A raw AP–PA performance difference could therefore partly reflect differences in who receives each acquisition type rather than acquisition-associated differences alone.

This project separates those questions.

First, it asks whether model missed-diagnosis reliability differs between AP and PA radiographs. It then asks how much that disparity changes when AP and PA patients are compared under the same measured age-and-sex composition.

---

## Study Design

The primary exposure is **radiographic acquisition view**:

* **PA** is the reference acquisition condition.
* **AP** is the exposed acquisition condition.

The primary outcome is the **false-negative rate (FNR)** among patients who truly have each disease.

The first stage of the analysis measures the raw AP–PA reliability disparity. A positive difference means that disease is missed more frequently on AP radiographs than on PA radiographs.

The second stage directly standardizes AP and PA to a common **age-band × sex distribution within the cohort**. Age and sex therefore serve as adjustment variables in the primary analysis; they are not themselves the primary fairness outcomes.

The final decomposition asks how much demographic standardization changes the observed acquisition disparity.

This produces three conceptually distinct quantities:

**Raw acquisition disparity.**
How different is missed-diagnosis reliability between AP and PA patients as they actually occur in the dataset?

**Demographically standardized acquisition disparity.**
How different would AP and PA reliability appear if both groups had the same measured age-and-sex composition?

**Change after standardization.**
How much of the observed acquisition disparity is attenuated, unchanged, or masked after accounting for measured demographic composition?

The analysis deliberately preserves these as separate questions.

---

## Interpreting the Results

Interpretation is hierarchical.

The study first determines whether there is evidence of a meaningful AP–PA reliability disparity. Only after that question is evaluated does it interpret what demographic standardization does to the disparity.

The standardized analysis can lead to four broad interpretations:

| Result                       | Interpretation                                                                                             |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Disparity becomes smaller    | **Demographic attenuation** — measured age and sex composition account for part of the observed difference |
| Disparity changes negligibly | **Demographically robust** — measured age and sex do not materially account for the observed difference    |
| Disparity becomes larger     | **Demographic masking** — measured demographic composition concealed part of the disparity                 |
| Evidence is too uncertain    | **Inconclusive**                                                                                           |

A crucial rule is that **demographic robustness does not establish the existence of an acquisition disparity**.

If AP and PA have essentially the same reliability before standardization, and standardization changes essentially nothing, the conclusion is that no meaningful acquisition disparity was detected—not that a disparity was found and proved demographically robust.

The implementation enforces this hierarchy in the primary reporting pathway.

---

## What the Study Can—and Cannot—Claim

This is an observational study.

AP acquisition is associated with factors that are not completely captured by age and sex, including clinical acuity, mobility, intensive-care status, portable imaging, supine positioning, equipment, image quality, tubes and devices, and care setting.

Consequently, a disparity that persists after demographic standardization **does not demonstrate that AP projection itself causes model error**.

The intended interpretation is:

> **Model reliability differs across acquisition conditions beyond what measured age and sex explain.**

Results are therefore described as **acquisition-associated**, not acquisition-caused.

**Confounding by indication is a central limitation of the study rather than a problem that demographic standardization is claimed to eliminate.**

---

## Why One Institution

The study trains and evaluates on MIMIC-CXR only.

The design originally carried a second independently trained inferential dataset, CheXpert, and a third, NIH ChestX-ray14, retained for descriptive contrast. The CheXpert arm was withdrawn **before any acquisition result was examined**: its five independently trained fold models reached validation macro-AUROC of roughly **0.51–0.52**, so their predictions could not support a false-negative-rate comparison of any kind.

The cause was investigated and **not established**. The shared training and evaluation code was exercised end to end on data with known signal and learned it, so no defect in that code accounts for the outcome, and no claim is made here that the CheXpert dataset is at fault. The defensible statement is narrow and sufficient: those models did not discriminate, and a model that does not discriminate cannot carry this study's estimand. The descriptive site was dropped alongside it, since a contrast site exists to be contrasted against a replication that no longer happens.

The withdrawal was driven by **model validity, not by the MIMIC result**, which had not been looked at when the decision was taken.

**What this costs.** The study loses external replication. Any pattern found here is a property of these models on this institution's data, and nothing in this design establishes that it transports to another hospital, scanner fleet, or labelling pipeline. That is recorded as a limitation rather than worked around; fold-to-fold agreement within MIMIC-CXR is not offered as a substitute, because five folds of one cohort share population, equipment, labelling and workflow.

---

## Data and Label Handling

The pipeline builds the MIMIC-CXR analysis cohort while preserving full provenance.

Dataset processing includes:

* source metadata and manifest validation;
* stable patient identification;
* image-to-patient alignment;
* acquisition-view normalization;
* demographic processing;
* pathology-label harmonization;
* uncertain-label handling;
* patient eligibility filtering;
* deterministic cohort construction; and
* one-image-per-patient selection where specified by the study design.

Uncertain pathology labels are **masked from the training loss rather than automatically imputed as negative**.

`No Finding` follows the project's mention-based labeling semantics. An examination without a mentioned modeled or unmodeled pathology may be considered normal according to the dataset-specific derivation contract, while positive pathology evidence prevents assignment to `No Finding`. This behavior is explicitly regression-tested.

Only supported AP and PA acquisition views enter the primary acquisition comparison.

---

## Preventing Patient Leakage

Patient-level separation is a fundamental invariant of the project.

Every out-of-fold prediction used downstream must come from a model that **did not train on that patient**.

The project previously identified an important reproducibility failure in which fold assignment depended on dataframe row position. Rebuilding a cohort could therefore reorder rows and silently change patient fold membership despite using the same random seed.

The splitting system was redesigned around **identity-stable assignment**.

Patients are stabilized by identity before seeded randomization, and the repository records both the configured splitting procedure and the realized patient membership.

Two fingerprints provide complementary guarantees:

* `split_fingerprint` identifies the realized patient-to-fold mapping for a site.
* `membership_fingerprint` identifies the realized train/validation/test roles for an individual fold.

Regression tests verify that arbitrary dataframe row reordering does not change either assignment.

---

## Provenance and Artifact Integrity

Research artifacts are not trusted simply because a file exists or because its filename contains a hash.

The project distinguishes between **configuration hashes** and **realized-data fingerprints**.

Configuration is tracked through progressively scoped hashes:

* `cohort_hash`
* `split_hash`
* `model_hash`
* `analysis_hash`

These describe the configuration governing different stages of the experiment.

They are intentionally different from realized split fingerprints.

For example, `split_hash` identifies the settings used to construct a split, while `split_fingerprint` identifies the patients who actually occupied those folds.

This distinction is important because identical settings do not, by themselves, prove identical patient membership.

Model checkpoints carry provenance information sufficient to verify their compatibility with the current experiment, including relevant site, fold, cohort, split, membership, architecture, and label-order information.

Checkpoint loading refuses incompatible provenance rather than silently accepting a stale model.

Primary analysis artifacts likewise carry upstream provenance so results can be traced back through the experimental pipeline.

---

## Configuration as the Single Source of Truth

The study is driven by:

```text
config/study_config.yaml
```

Scientific decisions that affect the experiment are intended to originate from this configuration rather than being independently redefined inside notebooks.

This includes items such as:

* the site and its inferential role;
* disease labels;
* acquisition exposure and ordering;
* demographic adjustment strata;
* age-band definitions;
* positivity requirements;
* power assumptions;
* clinically meaningful effects;
* equivalence margins;
* confidence levels;
* bootstrap settings;
* calibration targets;
* multiplicity procedures;
* model settings;
* fold construction;
* seeds; and
* augmentation policies.

Cross-module consistency tests protect key configuration assumptions, including the AP/PA ordering and agreement between adjustment, standardization, and positivity strata.

---

## Model Training

Models are trained on MIMIC-CXR using patient-level folds.

Model selection is based on prespecified predictive performance rather than the fairness/reliability outcome being investigated.

In particular:

> **AP–PA reliability results are never used for model selection or early stopping.**

This separation is important because selecting a model based on the disparity eventually being tested would contaminate the primary analysis.

Training also enforces label masking, architecture and label-order consistency, patient separation, checkpoint provenance, and deterministic experimental structure where appropriate.

Horizontal image flipping is prohibited because laterality and acquisition geometry are scientifically relevant to the study.

---

## Out-of-Fold Prediction

Primary downstream analyses operate on pooled **out-of-fold predictions**.

Each patient's prediction must come from the model corresponding to the fold in which that patient was held out.

OOF assembly verifies patient coverage, uniqueness, fold consistency, and expected split provenance.

The word "out-of-fold" is therefore treated as a property that must be demonstrated rather than merely a filename convention.

---

## Power and Analysis Tiers

Power analysis follows the current acquisition-primary design.

The relevant sample sizes are the numbers of disease-positive patients available in the AP and PA acquisition groups.

The study does **not** power the primary analysis using demographic-by-view subcells from the earlier study design.

Power determines whether an outcome has sufficient support for the prespecified AP–PA reliability comparison. Demographic positivity is evaluated separately because adequate power for an overall AP–PA comparison does not guarantee adequate support for age-and-sex standardization.

Labels may therefore be assigned to primary, exploratory, or descriptive roles according to the frozen power rules.

These tiers are established before primary model results are interpreted.

---

## Calibration and Operating Thresholds

Calibration and operating-point selection occur after training and before primary analysis.

Calibration decisions are based on appropriate validation data rather than held-out test outcomes.

The primary analysis uses a **common operating decision rule across AP and PA**, preventing view-specific threshold selection from artificially creating or eliminating the disparity being measured.

View-specific calibration, where examined, is treated as a sensitivity analysis because it can change the effective raw-score operating point for each acquisition group.

Calibration and threshold artifacts are provenance-tracked and frozen before primary inference.

---

## Statistical Analysis

The primary analysis proceeds in three stages.

First, the model's false-negative reliability is evaluated separately for disease-positive AP and PA patients.

Second, AP and PA are standardized to the same measured age-band × sex composition.

Third, the analysis measures how much that demographic standardization changes the observed acquisition disparity.

The statistical implementation includes:

* positivity and support diagnostics;
* direct demographic standardization;
* patient-level paired bootstrap inference;
* explicit handling of unusable bootstrap replicates;
* prespecified equivalence margins;
* confirmatory AP–PA hypothesis testing;
* multiplicity correction; and
* hierarchical interpretation of the demographic decomposition.

Bootstrap replicates with excessive instability can invalidate demographic interpretation rather than silently disappearing from the analysis.

---

## No Replication Stage

The design carried a third stage: repeat the whole sequence at a second independently trained institution and ask whether the direction and presence of the disparity agreed. That stage is gone with the second institution, and **nothing replaces it**.

Fold-to-fold agreement within MIMIC-CXR is not a substitute. Five folds of one cohort share population, equipment, labelling and workflow, so their agreement measures estimation stability, not transportability. No quantity computed in this study is described as replication.

---

## Supplementary Analyses

The repository retains supplementary demographic analyses that can examine questions such as:

* age-associated reliability differences;
* sex-associated reliability differences;
* demographic disparities within acquisition views; and
* demographic-by-acquisition interactions.

These analyses are intentionally separate from the primary acquisition pathway.

Legacy demographic-primary functions must not determine the primary AP-versus-PA conclusions.

---

## Repository Structure

```text
patient-or-xray/
│
├── config/
│   └── study_config.yaml
│
├── src/pxr/
│   ├── config.py
│   ├── prereg.py
│   ├── provenance.py
│   │
│   ├── data/
│   │   ├── cohort.py
│   │   ├── contracts.py
│   │   ├── cache.py
│   │   └── splits.py
│   │
│   ├── model/
│   │   └── train.py
│   │
│   └── stats/
│       ├── power.py
│       ├── calibration.py
│       ├── fairness.py
│       └── performance.py
│
├── notebooks/
│   ├── 01_build_cohorts.ipynb
│   ├── 02_power_gate.ipynb
│   ├── 03_freeze_prereg.ipynb
│   ├── 04_cache_images.ipynb
│   ├── 05_train.ipynb
│   ├── 06_calibrate_and_threshold.ipynb
│   ├── 07_primary_analysis.ipynb
│   └── 08_posthoc_analyses.ipynb
│
├── prereg/analysis_plan.md
├── scripts/restamp_checkpoints.py
├── requirements-tested.txt
├── tests/
│
└── README.md
```

The major responsibilities are:

`config.py` manages configuration access, scoped hashes, and cross-section validation.

`cohort.py` constructs harmonized analysis cohorts from dataset manifests.

`contracts.py` enforces structural guarantees on persisted research artifacts.

`splits.py` manages patient-level folds, realized split fingerprints, fold membership, and OOF assembly.

`cache.py` manages image caches and associated provenance.

`train.py` implements model training, prediction, checkpointing, and checkpoint provenance enforcement.

`power.py` implements the AP-versus-PA power gate and analysis-tier assignment.

`calibration.py` implements temperature scaling and operating-threshold selection.

`fairness.py` implements the primary acquisition-associated reliability analysis and demographic standardization.

`prereg.py` renders the analysis plan from the frozen study configuration.

`performance.py` computes view-specific classification and discrimination metrics.

`provenance.py` guards saved artifacts: manifests, overwrite refusal, partition checks and decision comparison.

---

## Pipeline

The intended analysis sequence is:

```text
02 → 03 → 04 → 05 → 06 → 08 → 09 → 11
```

Conceptually:

```text
Source data
    ↓
Cohort construction
    ↓
Power and eligibility
    ↓
Study/split freeze
    ↓
Image cache
    ↓
Model training + OOF prediction
    ↓
Calibration + threshold freezing
    ↓
Primary AP–PA analysis
    ↓
Post hoc analyses + artifact verification
```

Notebook 07 writes to `outputs/posthoc/` so saved originals are never replaced. Notebook 08 re-scores a sample from each checkpoint on GPU and compares rebuilt decisions with the saved ones, so notebook 07's tables should not be relied on until it finishes. The 85% and 95% operating points in notebook 08 are post hoc.

A downstream artifact should never be reused when its required upstream provenance no longer matches.

---

## Testing and Quality Assurance

The repository includes a substantial automated regression suite covering both conventional software behavior and research-specific invariants.

Current test results:

```text
1,020 passed
5 skipped
ruff clean
```

The five skipped tests are docstring examples marked `# doctest: +SKIP` because they need real metadata or a built cohort (`verify_manifest`, `build_cohort`, `validate_primary_cohort`, `assign_folds`, `fold_membership`). Each of those functions has its own executing unit tests.

CI runs the same checks on every push with synthetic fixtures, so it needs no patient data, Drive credentials or GPU.

`tests/test_golden_statistics.py` pins the statistical chain to values recorded before a change, on synthetic data. A failure there means a calculation moved, which is a scientific change to document rather than a test to update. Notebooks 01 to 04 run unstubbed on a synthetic tree; notebooks 06, 07 and 08 run with inference stubbed; notebook 05 runs up to its training guard.

The model-training test suite contains **55 executing tests** covering critical behaviors including checkpoint provenance, wrong split rejection, wrong membership rejection, site and fold mismatches, reordered labels, architecture mismatches, cohort mismatches, missing provenance, provenance bypass attempts, train/validation overlap, prohibited horizontal flipping, best-epoch restoration, and prediction-ID alignment.

CI also guards against accidental disappearance of model-layer test coverage.

The project treats historical failures as regression tests wherever possible.

---

## Reproducibility Philosophy

A reproducible research pipeline requires more than fixed random seeds.

This project distinguishes between reproducing the **experimental design** and demanding unnecessary bit-for-bit equality from nondeterministic GPU operations.

The reproducibility objective is that another researcher with the same source data, frozen configuration, and repository version can reconstruct:

* the same cohort definition;
* the same patient eligibility logic;
* the same patient partitions;
* the same model-training protocol;
* the same OOF prediction structure;
* the same calibration and threshold decisions;
* the same statistical estimands; and
* substantively equivalent research conclusions.

Configuration hashes, realized split fingerprints, checkpoint metadata, artifact provenance, automated tests, and frozen analysis decisions work together to support that objective.

---

## Current Regeneration State

The manuscript reports results from notebooks already run, with artifacts saved in the study's private Drive. Notebooks 07 and 08 regenerate the reported tables from those artifacts and compare them with the original estimates.

Existing trained models do **not automatically require GPU retraining**. Notebooks 07 and 08 test the real checkpoints at runtime. If a checkpoint fails its provenance assertions, it must not be reused.

Following changes to downstream analysis configuration, stale artifacts should be regenerated according to their dependency boundary rather than indiscriminately retraining the entire pipeline.

---

## Research Integrity Principles

Several principles govern development of this repository:

**Do not select on the result being studied.** Model selection is based on predictive validation performance, not acquisition-associated reliability.

**Do not trust filenames as provenance.** Verify the contents and realized patient membership.

**Do not trust balanced folds as evidence of correct splitting.** Patient identity must be stable under row reordering.

**Do not trust "OOF" as a label.** Demonstrate that each prediction came from a model that did not train on that patient.

**Do not silently reinterpret missing data.** Missingness and uncertain labels must follow explicit policies.

**Do not change methodology in response to an inconvenient result.** Null results are valid research outcomes.

**Do not overstate causal evidence.** Demographic standardization does not transform observational acquisition differences into causal effects.

**Do not regenerate more than necessary.** Every defect should have a defined artifact invalidation boundary.

**Do not trust a green test count without knowing what was actually tested.** Test discovery and critical-module coverage are themselves QA requirements.

---

## Scope of the Fairness Claim

The word *fairness* in this project refers to the distribution of model reliability across clinically meaningful acquisition pathways.

The study does not assume that acquisition view is itself a protected demographic characteristic. Instead, it asks whether an imaging pathway disproportionately associated with particular patient circumstances is also associated with systematically different model error.

The demographic standardization component then asks whether measured age and sex composition account for that reliability difference.

This distinction is central to the project:

> **The study is not primarily asking whether the model treats demographic groups differently. It is asking whether model errors differ across AP and PA acquisition conditions, and whether measured demographic composition helps explain that difference.**

---

## Limitations

The study has several important limitations that should remain visible when interpreting its results.

Most importantly, AP versus PA is not randomized. Acquisition view can encode clinical severity, mobility, positioning, portable imaging, equipment, and care setting. Age-and-sex standardization therefore addresses only measured demographic composition and cannot isolate the causal effect of projection.

FNR is also threshold-dependent, making calibration and operating-point selection important components of the experimental design.

**The study has no external replication.** This is the single largest limitation. Findings describe these models on MIMIC-CXR, and nothing here establishes that they hold at another institution, on other equipment, or under a different labelling pipeline. Label generation in MIMIC-CXR is itself report-derived, so a missed finding may reflect the report as much as the radiograph.

---

## Project Status

A manuscript is in preparation. The final tables, figures and supplementary outputs are produced by notebooks 07 and 08 from the saved study artifacts, as described under *Reproducing the manuscript*.

The main limitation for outside researchers is that the image selection step is not included (see *Known gap*).

---

## Citation

A formal citation will be added following publication.

Until then, please cite the repository and project title when referring to this work:

> **Is It the Patient or the X-Ray? Acquisition-Associated Reliability Disparities in Chest X-Ray AI Using MIMIC-CXR.**

---

## License

Add the project's chosen software and research-data licensing information here before public release. Dataset access remains subject to the licence, data-use agreement, and credentialing requirements of MIMIC-CXR and PhysioNet.
