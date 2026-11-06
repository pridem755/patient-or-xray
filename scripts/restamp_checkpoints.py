"""Re-stamp MIMIC checkpoints after the single-site scope reduction.

Why this exists
---------------
Removing the CheXpert and NIH site definitions changed every scoped configuration
hash, because ``HASH_SCOPES`` covers whole config sections. No MIMIC-relevant
setting changed: the site block, analysis labels, observation schema, cohort rules,
demographics, split settings and every model hyperparameter are byte-identical. The
only model-section difference is the removal of ``robustness_architecture``, which
``build_model`` never supported.

So the trained models are still models of exactly the same patients under exactly
the same partition - but ``CheckpointProvenance.cohort_hash`` records the old stamp,
and ``load_checkpoint`` refuses on it. Retraining to fix a stamp would burn GPU time
for no scientific gain.

What this does and does not do
------------------------------
It updates the **configuration stamp** only, and only after verifying the
**data-derived** identity that actually matters:

* ``split_fingerprint`` recomputed from the rebuilt cohort must equal the one on the
  checkpoint - this is the proof that the patient-to-fold mapping is unchanged;
* ``membership_fingerprint`` must equal the one on the checkpoint, proving the same
  patients chose the stopping epoch;
* label order, architecture, site and fold must match;
* every model-determining training setting recorded in the sidecar
  ``{site}_fold{fold}_config.json`` must equal the current ``TrainConfig``, via the
  shared ``pxr.model.train.training_settings_differ``. ``load_checkpoint`` applies
  the same comparison on the normal load path, so there is one implementation of
  what "same experiment" means rather than two that can drift apart.

If any of those differ the checkpoint is left untouched and reported. Nothing here
overwrites a fingerprint; a fingerprint mismatch is a real invalidation and must be
answered by retraining, not by re-stamping.

Run it after notebooks 02 and 04 have regenerated the cohort and folds under the new
hashes, and before notebook 06.

    python scripts/restamp_checkpoints.py --dry-run
    python scripts/restamp_checkpoints.py --apply
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from pxr.config import load_config
from pxr.data.splits import fold_membership, membership_fingerprint, split_fingerprint
from pxr.model.train import (
    CheckpointProvenance,
    TrainError,
    read_checkpoint,
    training_config_from,
    training_settings_differ,
)

SITE = "mimic-cxr"


def main() -> int:
    """Run the re-stamp and return the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/study_config.yaml")
    ap.add_argument("--apply", action="store_true",
                    help="write the new stamp; without it nothing is modified")
    ap.add_argument("--dry-run", action="store_true", help="explicit no-op mode")
    args = ap.parse_args()
    if args.apply and args.dry_run:
        ap.error("--apply and --dry-run are mutually exclusive")

    import torch

    cfg = load_config(args.config)
    root = cfg.require_root()
    cohorts, splits, models = (root / cfg.paths[k] for k in ("cohorts", "splits", "models"))
    train_cfg = training_config_from(cfg)

    cohort_path = cohorts / cfg.artifact_name("cohort", site=SITE)
    folds_path = splits / f"folds_{cfg.split_hash}.parquet"
    for path, notebook in ((cohort_path, "02"), (folds_path, "04")):
        if not path.exists():
            return fail(f"{path.name} not found. The scope reduction moved the config "
                        f"hashes, so run notebook {notebook} first to regenerate it "
                        "under the new stamp.")

    cohort = pd.read_parquet(cohort_path)
    folds = pd.read_parquet(folds_path)
    cohort = cohort.merge(folds[folds.site == SITE][["patient_id", "fold"]],
                          on="patient_id", how="left")
    if cohort["fold"].isna().any():
        return fail("some patients have no fold; re-run notebook 04 first")

    expected_split = split_fingerprint(cohort, site=SITE)
    print(f"cohort rebuilt under {cfg.cohort_hash}; split fingerprint {expected_split}")

    membership = {}
    for fold in range(cfg.n_folds):
        role = fold_membership(
            fold, cohort, stratify_by=cfg.stratify_by,
            val_stratify_by=cfg.val_stratify_by, n_folds=cfg.n_folds,
            val_fraction=cfg.val_fraction, min_val_stratum=cfg.min_val_stratum,
            seed=cfg.splits["seed"])
        membership[fold] = membership_fingerprint(role, cohort, fold=fold, site=SITE)

    restamped, skipped, refused = [], [], []
    for fold in range(cfg.n_folds):
        path = models / f"{SITE}_fold{fold}.pt"
        if not path.exists():
            skipped.append((path.name, "absent"))
            continue

        try:
            payload = read_checkpoint(path)
        except TrainError as exc:
            refused.append((path.name, str(exc)))
            continue
        prov = CheckpointProvenance(**payload["provenance"])

        problems = []
        if prov.split_fingerprint != expected_split:
            problems.append(f"split {prov.split_fingerprint} != {expected_split}")
        if prov.membership_fingerprint != membership[fold]:
            problems.append(
                f"membership {prov.membership_fingerprint} != {membership[fold]}")
        if list(prov.labels) != list(train_cfg.labels):
            problems.append("label order differs")
        if prov.architecture != train_cfg.architecture:
            problems.append(f"architecture {prov.architecture}")
        if prov.site != SITE or int(prov.fold) != fold:
            problems.append(f"site/fold {prov.site}/{prov.fold}")
        problems += training_settings_differ(models, SITE, fold, train_cfg)
        if problems:
            refused.append((path.name, "; ".join(problems)))
            continue

        if prov.cohort_hash == cfg.cohort_hash:
            skipped.append((path.name, "already stamped"))
            continue

        restamped.append((path.name, prov.cohort_hash, cfg.cohort_hash))
        if args.apply:
            keep_original(path, path.with_suffix(".pt.pre-restamp"))
            payload["provenance"]["cohort_hash"] = cfg.cohort_hash
            torch.save(payload, path)
            migrate_history(models, SITE, fold, cfg.cohort_hash,
                            expected_split, membership[fold])

    print()
    for name, old, new in restamped:
        print(f"  {'RESTAMPED' if args.apply else 'would restamp'} {name}: {old} -> {new}")
    for name, why in skipped:
        print(f"  skipped   {name}: {why}")
    for name, why in refused:
        print(f"  REFUSED   {name}: {why}")

    print(f"\n{len(restamped)} to re-stamp, {len(skipped)} skipped, {len(refused)} refused")
    if refused:
        return fail("a refused checkpoint is genuinely invalid - retrain that fold; "
                    "its partition is not the one in hand")
    if not args.apply:
        print("dry run: nothing written. Re-run with --apply to update the stamps.")
    else:
        print("originals kept alongside as *.pt.pre-restamp")
    return 0


def keep_original(path: Path, backup: Path) -> None:
    """Back a file up once, so a later re-stamp cannot replace the true original."""
    if not backup.exists():
        shutil.copy2(path, backup)


def migrate_history(models: Path, site: str, fold: int, cohort_hash: str,
                    split_fp: str, membership_fp: str) -> None:
    """Stamp an existing history with the provenance the checkpoint just proved.

    Histories written before stamping existed carry no provenance columns, so
    notebook 06 refuses to plot them. Retraining purely to obtain a stamped history
    would be absurd; the fingerprints were verified above, so the same values that
    certify the checkpoint certify its history.
    """
    path = models / f"{site}_fold{fold}_history.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    keep_original(path, path.with_suffix(".csv.pre-restamp"))
    frame.assign(site=site, fold=fold, cohort_hash=cohort_hash,
                 split_fingerprint=split_fp,
                 membership_fingerprint=membership_fp).to_csv(path, index=False)


def fail(message: str) -> int:
    """Report why the re-stamp stopped and return a failure code."""
    print(f"\nSTOP: {message}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
