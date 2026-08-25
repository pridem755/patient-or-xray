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
  ``{site}_fold{fold}_config.json`` must equal the current ``TrainConfig`` -
  image size, learning rate, weight decay, batch size, epoch budget, patience,
  warmup, positive weighting and its cap, every augmentation parameter, and the
  seed.

That last check exists because ``CheckpointProvenance`` records none of those
fields, so ``assert_matches`` cannot see them. Without it a checkpoint trained at a
different learning rate, image size or augmentation setting would be re-stamped as
current and the paper would report settings that did not produce it. The sidecar is
written by ``train_fold`` at training time and, before this, was never read back.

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
from pxr.model.train import CheckpointProvenance, training_config_from

SITE = "mimic-cxr"


def main() -> int:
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
    root = Path(cfg.paths["drive_root"])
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

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "provenance" not in payload:
            refused.append((path.name, "no provenance recorded"))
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
        problems += training_settings_differ(models, fold, train_cfg)
        if problems:
            refused.append((path.name, "; ".join(problems)))
            continue

        if prov.cohort_hash == cfg.cohort_hash:
            skipped.append((path.name, "already stamped"))
            continue

        restamped.append((path.name, prov.cohort_hash, cfg.cohort_hash))
        if args.apply:
            shutil.copy2(path, path.with_suffix(".pt.pre-restamp"))
            payload["provenance"]["cohort_hash"] = cfg.cohort_hash
            torch.save(payload, path)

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


#: Settings that determine the trained weights. ``num_workers`` is excluded: it
#: changes throughput, not the model. ``labels`` and ``architecture`` are already
#: checked against the checkpoint's own provenance.
MODEL_DETERMINING = (
    "image_size", "batch_size", "lr", "weight_decay", "max_epochs", "patience",
    "warmup_epochs", "mixed_precision", "positive_weighting", "max_positive_weight",
    "rotation_degrees", "translate_fraction", "scale_range", "horizontal_flip", "seed",
)


def training_settings_differ(models: Path, fold: int, train_cfg) -> list[str]:
    """Compare the sidecar training config against the current one.

    Returns a list of human-readable differences, empty when they agree. A missing
    sidecar is itself a difference: without it there is no record of how the
    checkpoint was trained, so nothing can be certified about it.
    """
    sidecar = models / f"{SITE}_fold{fold}_config.json"
    if not sidecar.exists():
        return [f"no training config recorded at {sidecar.name}"]

    import json

    recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    out = []
    for field in MODEL_DETERMINING:
        if field not in recorded:
            out.append(f"{field} absent from the recorded config")
            continue
        # train_fold stores str(value); compare in that form
        now, then = str(getattr(train_cfg, field)), str(recorded[field])
        if now != then:
            out.append(f"{field} was {then}, config now says {now}")
    return out


def fail(message: str) -> int:
    print(f"\nSTOP: {message}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
