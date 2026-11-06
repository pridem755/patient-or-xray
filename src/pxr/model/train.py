"""Model training, prediction and checkpoint provenance."""

from __future__ import annotations

import json
import pickle
import random
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "TrainError",
    "TrainConfig",
    "EpochRecord",
    "TrainingHistory",
    "CachedImageDataset",
    "build_model",
    "masked_bce_loss",
    "positive_weights",
    "macro_auroc",
    "train_fold",
    "predict",
    "rescore_difference",
    "CheckpointProvenance",
    "save_checkpoint",
    "read_checkpoint",
    "load_checkpoint",
]


class TrainError(RuntimeError):
    """Raised when training cannot proceed or its inputs are inconsistent."""


@dataclass
class TrainConfig:
    """Everything that defines a training run.

    Defaults follow the conventional multi-label chest-radiography recipe. Every
    value is read from ``study_config.yaml`` in practice, so a change is recorded in
    the config hash rather than living only in a notebook cell.
    """

    labels: list[str]
    architecture: str = "densenet121"
    image_size: int = 224
    batch_size: int = 32
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-5
    max_epochs: int = 30
    patience: int = 5
    warmup_epochs: int = 1
    mixed_precision: bool = True
    positive_weighting: bool = True
    max_positive_weight: float = 20.0
    rotation_degrees: float = 5.0
    translate_fraction: float = 0.05
    scale_range: tuple[float, float] = (0.95, 1.05)
    horizontal_flip: bool = False        # Prohibited: flipping reverses laterality
    num_workers: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        if self.horizontal_flip:
            raise TrainError(
                "horizontal_flip reverses laterality; the study's exposure is "
                "acquisition geometry, so this augmentation is not permitted"
            )
        if not self.labels:
            raise TrainError("no labels to train on")


@dataclass
class EpochRecord:
    """One epoch's metrics."""

    epoch: int
    train_loss: float
    val_loss: float
    val_macro_auroc: float
    lr: float
    seconds: float


@dataclass
class CheckpointProvenance:
    """Partition a checkpoint was trained under.

    Both fingerprints are needed: the split fixes the outer folds, the membership
    fixes which development patients were held out for validation.
    """

    site: str
    fold: int
    split_fingerprint: str
    membership_fingerprint: str
    labels: list[str]
    architecture: str
    cohort_hash: str | None = None
    best_epoch: int = -1
    best_val_macro_auroc: float = float("nan")
    n_train: int = 0
    n_val: int = 0

    def as_dict(self) -> dict:
        """Return the provenance as a plain dictionary."""
        return dict(vars(self))

    def assert_matches(
        self,
        *,
        split_fingerprint: str,
        membership_fingerprint: str,
        site: str | None = None,
        fold: int | None = None,
        labels: list[str] | None = None,
        architecture: str | None = None,
        cohort_hash: str | None = None,
    ) -> None:
        """Raise unless this checkpoint belongs to the experiment in hand.

        Label order is checked, not just membership: the classifier head is
        positional, so a reordered list yields valid tensors attached to the
        wrong diseases.

        Raises
        ------
        TrainError
            On any mismatch, naming what differs.
        """
        where = f"{self.site} fold {self.fold}"
        if site is not None and site != self.site:
            raise TrainError(f"{where}: expected site {site!r}")
        if fold is not None and int(fold) != int(self.fold):
            raise TrainError(f"{where}: expected fold {fold}")
        if split_fingerprint != self.split_fingerprint:
            raise TrainError(
                f"{where}: trained under fold mapping {self.split_fingerprint}, "
                f"but {split_fingerprint} is in hand. Patients it trained on are "
                "now in its test fold."
            )
        if membership_fingerprint != self.membership_fingerprint:
            raise TrainError(
                f"{where}: folds match but the train/validation split does not "
                f"({self.membership_fingerprint} at training, "
                f"{membership_fingerprint} now)."
            )
        if labels is not None and list(labels) != list(self.labels):
            raise TrainError(
                f"{where}: label order differs from training. The head is "
                f"positional, so scores would attach to the wrong diseases. "
                f"Trained on {list(self.labels)}."
            )
        if architecture is not None and architecture != self.architecture:
            raise TrainError(
                f"{where}: trained as {self.architecture}, not {architecture}"
            )
        if cohort_hash is not None and cohort_hash != self.cohort_hash:
            raise TrainError(
                f"{where}: trained on cohort {self.cohort_hash}, "
                f"but {cohort_hash} is in hand."
            )


# --- Training-configuration provenance ---

#: Settings that determine the trained weights.
MODEL_DETERMINING: tuple[str, ...] = (
    "image_size", "batch_size", "lr", "weight_decay", "max_epochs", "patience",
    "warmup_epochs", "mixed_precision", "positive_weighting", "max_positive_weight",
    "rotation_degrees", "translate_fraction", "scale_range", "horizontal_flip", "seed",
)

#: Fields deliberately outside the comparison, with the reason.
EXEMPT_FROM_PROVENANCE: dict[str, str] = {
    "labels": "carried on the checkpoint provenance",
    "architecture": "carried on the checkpoint provenance",
    "num_workers": "affects throughput, not weights",
}


def training_config_path(directory: str | Path, site: str, fold: int) -> Path:
    """Where :func:`train_fold` records the settings a checkpoint was trained under."""
    return Path(directory) / f"{site}_fold{fold}_config.json"


def training_settings_differ(
    directory: str | Path, site: str, fold: int, config: TrainConfig
) -> list[str]:
    """Differences between a checkpoint's recorded training settings and ``config``.

    Returns an empty list when they agree.

    :class:`CheckpointProvenance` records no hyperparameter, so
    :meth:`CheckpointProvenance.assert_matches` cannot see a changed learning rate,
    input size, augmentation or seed. :func:`train_fold` writes them to a sidecar at
    training time; this is what reads them back. Without it a checkpoint trained
    under different settings loads cleanly and the study reports settings that did
    not produce it.

    A missing sidecar is itself a difference. It is not evidence of agreement: it is
    the absence of any record, and cannot be treated as equivalence.
    """
    sidecar = training_config_path(directory, site, fold)
    if not sidecar.exists():
        return [f"no training configuration recorded at {sidecar.name}"]

    recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    out: list[str] = []
    for name in MODEL_DETERMINING:
        if name not in recorded:
            out.append(f"{name} absent from the recorded configuration")
            continue
        # Comparing as strings: train_fold stores str(value)
        now, then = str(getattr(config, name)), str(recorded[name])
        if now != then:
            out.append(f"{name} was {then}, configuration now says {now}")
    return out



HISTORY_PROVENANCE: tuple[str, ...] = (
    "site", "fold", "cohort_hash", "split_fingerprint", "membership_fingerprint",
)


def history_path(directory: str | Path, site: str, fold: int) -> Path:
    """Where :func:`train_fold` records a fold's epoch-by-epoch history."""
    return Path(directory) / f"{site}_fold{fold}_history.csv"


def history_provenance_differs(
    directory: str | Path, site: str, fold: int, provenance: CheckpointProvenance
) -> list[str]:
    """Differences between a history file's provenance and a checkpoint's.

    Returns an empty list when they agree. A history written before this stamping
    existed carries no provenance columns; that is reported rather than assumed
    equivalent, because an unstamped history cannot be shown to describe the
    checkpoint beside it.
    """
    path = history_path(directory, site, fold)
    if not path.exists():
        return [f"no training history at {path.name}"]

    frame = pd.read_csv(path)
    missing = [c for c in HISTORY_PROVENANCE if c not in frame.columns]
    if missing:
        return [f"{path.name} predates history stamping (no {', '.join(missing)})"]

    expected = {
        "site": provenance.site, "fold": int(provenance.fold),
        "cohort_hash": provenance.cohort_hash,
        "split_fingerprint": provenance.split_fingerprint,
        "membership_fingerprint": provenance.membership_fingerprint,
    }
    out = []
    for column, want in expected.items():
        seen = set(frame[column].dropna().astype(str))
        if seen != {str(want)}:
            out.append(f"{column} is {sorted(seen)}, checkpoint says {want}")
    return out


def save_checkpoint(
    model,
    provenance: CheckpointProvenance,
    directory: str | Path,
    *,
    state: dict | None = None,
) -> Path:
    """Write weights and provenance to one file and return its path."""
    import torch

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{provenance.site}_fold{provenance.fold}.pt"
    torch.save(
        {
            "state_dict": state if state is not None else model.state_dict(),
            "provenance": provenance.as_dict(),
        },
        path,
    )
    return path


def read_checkpoint(path: str | Path) -> dict:
    """Read a checkpoint's payload without executing anything stored in it.

    Checkpoints hold only tensors and plain values, so the restricted unpickler
    suffices. A file that needs more is damaged or is not one of ours.
    """
    import torch

    path = Path(path)
    if not path.exists():
        raise TrainError(f"no checkpoint at {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise TrainError(
            f"{path.name} could not be read as a checkpoint. It may be truncated, or it "
            f"holds objects other than tensors and plain values: {exc}"
        ) from exc
    if not isinstance(payload, dict) or "provenance" not in payload:
        raise TrainError(
            f"{path.name} carries no provenance and cannot be shown to be "
            "out-of-fold for anyone; retrain it"
        )
    return payload


def load_checkpoint(
    path: str | Path,
    *,
    split_fingerprint: str,
    membership_fingerprint: str,
    labels: list[str],
    architecture: str,
    site: str | None = None,
    fold: int | None = None,
    cohort_hash: str | None = None,
    train_config: TrainConfig | None = None,
):
    """Load a checkpoint, refusing one from a different experiment.

    Both fingerprints, the labels and the architecture are required, and every pipeline
    call also passes ``site``, ``fold`` and ``cohort_hash``. A checkpoint that is loaded
    without being checked is the failure this exists to prevent.

    ``train_config`` extends the check past what the provenance record can express.
    :class:`CheckpointProvenance` stores no hyperparameter, so without it a
    checkpoint trained at a different learning rate, input size, augmentation
    setting or seed matches on every recorded field and loads cleanly. Passing the
    current :class:`TrainConfig` compares it against the sidecar
    :func:`train_fold` wrote at training time, and a missing sidecar is refused
    rather than read as agreement. **Every pipeline call site passes it**; it is
    optional only so that unit tests can exercise provenance-field matching alone.

    Returns
    -------
    (model, provenance)

    Raises
    ------
    TrainError
        If the file is absent, carries no provenance, does not match, or - when
        ``train_config`` is given - was trained under different settings.
    """
    path = Path(path)
    payload = read_checkpoint(path)
    provenance = CheckpointProvenance(**payload["provenance"])
    if train_config is not None:
        differences = training_settings_differ(
            path.parent, provenance.site, int(provenance.fold), train_config)
        if differences:
            raise TrainError(
                f"{path.name} was trained under different settings from the current "
                f"configuration, so it cannot be reported as this experiment: "
                + "; ".join(differences)
            )
    provenance.assert_matches(
        split_fingerprint=split_fingerprint,
        membership_fingerprint=membership_fingerprint,
        site=site,
        fold=fold,
        labels=list(labels),
        architecture=architecture,
        cohort_hash=cohort_hash,
    )
    model = build_model(architecture, len(labels), pretrained=False)
    model.load_state_dict(payload["state_dict"])
    return model, provenance


@dataclass
class TrainingHistory:
    """The record of a fold's training run."""

    site: str
    fold: int
    epochs: list[EpochRecord] = field(default_factory=list)
    best_epoch: int = -1
    best_val_macro_auroc: float = float("nan")
    stopped_early: bool = False

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([vars(e) for e in self.epochs])

    def summary(self) -> str:
        return (
            f"{self.site} fold {self.fold}: best macro-AUROC "
            f"{self.best_val_macro_auroc:.4f} at epoch {self.best_epoch}"
            f"{' (early stop)' if self.stopped_early else ''}"
        )


# --- Metrics and loss ---


def positive_weights(
    labels: np.ndarray, *, cap: float = 20.0
) -> np.ndarray:
    """Per-label ``negatives / positives``, bounded to ``[1, cap]``.

    Computed from the training fold alone.

    Both bounds are load-bearing. The cap stops a label at 0.2% prevalence earning a
    weight near 500, whose gradients would swamp every other label in a shared
    multi-label head.

    The floor of 1 matters for a reason specific to these labels. They are
    mention-based: an unmentioned finding is *missing*, not negative, so a label can
    carry far more positives than explicit negatives. Atelectasis at MIMIC has
    thousands of positives against a handful of recorded negatives, and the raw ratio
    is then about 0.003 - which would multiply the positive-class loss by almost
    zero and leave the model unable to learn the label at all. Weighting exists to
    raise the cost of missing rare positives; it must never lower it.

    Missing entries are excluded from both counts, so a label's weight reflects the
    images where it was actually recorded.

    Examples
    --------
    >>> rare = np.zeros((1000, 1)); rare[:10] = 1
    >>> float(positive_weights(rare)[0])          # 99:1 negatives, capped
    20.0
    >>> lopsided = np.full((1000, 1), np.nan); lopsided[:900] = 1; lopsided[900:910] = 0
    >>> float(positive_weights(lopsided)[0])      # floored, never below 1
    1.0
    """
    weights = np.ones(labels.shape[1], dtype=np.float32)
    for j in range(labels.shape[1]):
        column = labels[:, j]
        observed = column[~np.isnan(column)]
        positives = float((observed == 1).sum())
        negatives = float((observed == 0).sum())
        if positives > 0:
            weights[j] = float(np.clip(negatives / positives, 1.0, cap))
    return weights


def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, np.ndarray]:
    """Macro-averaged AUROC, skipping labels without both classes present.

    Returns
    -------
    (macro, per_label)
        ``per_label`` holds ``nan`` where a label could not be scored, so a fold
        missing a rare label's positives is visible rather than silently averaged
        away.
    """
    from sklearn.metrics import roc_auc_score

    per_label = np.full(y_true.shape[1], np.nan, dtype=float)
    for j in range(y_true.shape[1]):
        mask = ~np.isnan(y_true[:, j])
        truth = y_true[mask, j]
        if len(np.unique(truth)) < 2:
            continue
        per_label[j] = roc_auc_score(truth, y_score[mask, j])
    return float(np.nanmean(per_label)) if np.any(~np.isnan(per_label)) else float("nan"), per_label


def masked_bce_loss(logits, targets, pos_weight=None):
    """Binary cross-entropy that ignores missing labels.

    A target of ``nan`` contributes no gradient for that image and label. The loss is
    averaged over observed entries only, so a batch full of unrecorded labels does
    not dilute the signal from those that were recorded.
    """
    import torch
    import torch.nn.functional as F

    observed = ~torch.isnan(targets)
    if not observed.any():
        return logits.sum() * 0.0     # Preserving the graph for an empty batch

    safe = torch.nan_to_num(targets, nan=0.0)
    per_element = F.binary_cross_entropy_with_logits(
        logits, safe, reduction="none",
        pos_weight=pos_weight.to(logits.device) if pos_weight is not None else None,
    )
    return (per_element * observed).sum() / observed.sum()


# --- Data ---


class CachedImageDataset:
    """Serves images from the memmap cache with their labels.

    The cache stores raw ``uint8`` pixels, so normalisation and the
    grayscale-to-three-channel expansion ImageNet weights expect happen here - where
    they are visible beside the model and can change without rebuilding the cache.

    Augmentation applies to training only; validation and test see the image as
    stored, so their metrics are not perturbed by randomness.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        cache_index,
        labels: list[str],
        *,
        train: bool,
        config: TrainConfig,
    ):
        if cache_index.image_size != config.image_size:
            raise TrainError(
                f"the cache holds {cache_index.image_size}px images but the configuration "
                f"says {config.image_size}px; rebuild the cache or correct model.image_size"
            )
        self.frame = frame.reset_index(drop=True)
        self.cache = cache_index
        self.labels = labels
        self.train = train
        self.config = config
        self._transform = self._build_transform()

    def _build_transform(self) -> Callable | None:
        if not self.train:
            return None
        from torchvision import transforms

        return transforms.RandomAffine(
            degrees=self.config.rotation_degrees,
            translate=(self.config.translate_fraction, self.config.translate_fraction),
            scale=self.config.scale_range,
        )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        import torch

        from pxr.data.cache import read_images

        row = self.frame.iloc[idx]
        pixels = read_images(self.cache, [row["image_id"]])[0]

        # Normalizing uint8 to [0,1], then applying ImageNet statistics on three channels
        image = torch.from_numpy(pixels).float().div_(255.0).unsqueeze(0)
        if self._transform is not None:
            image = self._transform(image)
        image = image.repeat(3, 1, 1)
        image = (image - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(3, 1, 1)

        targets = torch.tensor(
            [float(row[label]) if pd.notna(row[label]) else float("nan")
             for label in self.labels],
            dtype=torch.float32,
        )
        return image, targets


# --- Model ---


def build_model(architecture: str, n_labels: int, *, pretrained: bool = True):
    """A pretrained backbone with a fresh multi-label head.

    ImageNet initialisation is standard for chest radiography and materially better
    than training from scratch at this cohort size; the three-channel expansion in
    the dataset exists to satisfy it.
    """
    import torch.nn as nn
    from torchvision import models

    if architecture == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, n_labels)
        return model
    if architecture == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, n_labels)
        return model
    raise TrainError(f"unsupported architecture: {architecture!r}")


# --- Training ---


def _seed_worker(worker_id: int) -> None:
    """Seed a DataLoader worker from the parent's per-worker seed."""
    import torch

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def _loader(dataset, config: TrainConfig, *, shuffle: bool, seed: int | None = None):
    """Build a DataLoader with reproducible shuffling and worker seeding."""
    import torch
    from torch.utils.data import DataLoader

    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(config.seed if seed is None else seed)

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
        worker_init_fn=_seed_worker,
    )


def train_fold(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    cache_index,
    config: TrainConfig,
    *,
    site: str,
    fold: int,
    checkpoint_dir: str | Path | None = None,
    device: str | None = None,
    progress: Callable[[str], None] = print,
    split_fingerprint: str = "",
    membership_fingerprint: str = "",
    cohort_hash: str | None = None,
) -> tuple[object, TrainingHistory]:
    """Train one fold and return the best model by validation macro-AUROC.

    The learning rate follows a linear warmup into a cosine decay - the conventional
    schedule, worth a point or two of AUROC over a flat rate and not tuned to these
    data. Training stops when validation macro-AUROC has not improved for
    ``patience`` epochs, and the returned model is the best epoch's, not the last.

    Parameters
    ----------
    split_fingerprint, membership_fingerprint, cohort_hash
        Partition being trained under, recorded in the checkpoint. Both
        fingerprints are required when ``checkpoint_dir`` is given.

    Raises
    ------
    TrainError
        If the frames overlap, or a checkpoint would be written without
        provenance.
    """
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import LambdaLR

    if checkpoint_dir is not None and not (split_fingerprint and membership_fingerprint):
        missing = [
            name for name, value in (
                ("split_fingerprint", split_fingerprint),
                ("membership_fingerprint", membership_fingerprint),
            ) if not value
        ]
        raise TrainError(
            f"cannot write a checkpoint without {' and '.join(missing)}: it could "
            "not be shown to be out-of-fold for anyone"
        )

    overlap = set(train_frame["patient_id"]) & set(val_frame["patient_id"])
    if overlap:
        raise TrainError(
            f"{len(overlap)} patient(s) appear in both train and validation; the "
            "stopping point would be chosen on data the model trained on"
        )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.seed + fold)
    np.random.seed(config.seed + fold)

    train_set = CachedImageDataset(train_frame, cache_index, config.labels,
                                   train=True, config=config)
    val_set = CachedImageDataset(val_frame, cache_index, config.labels,
                                 train=False, config=config)
    train_loader = _loader(train_set, config, shuffle=True,
                           seed=config.seed + fold)
    val_loader = _loader(val_set, config, shuffle=False)

    model = build_model(config.architecture, len(config.labels)).to(device)
    optimiser = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    pos_weight = None
    if config.positive_weighting:
        weights = positive_weights(
            train_frame[config.labels].to_numpy(dtype=float), cap=config.max_positive_weight
        )
        pos_weight = torch.tensor(weights)
        progress(f"  positive weights: {dict(zip(config.labels, weights.round(1), strict=True))}")

    steps = max(1, len(train_loader))
    total = config.max_epochs * steps
    warmup = config.warmup_epochs * steps

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progressed = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + np.cos(np.pi * min(1.0, progressed)))

    scheduler = LambdaLR(optimiser, schedule)
    use_amp = config.mixed_precision and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = TrainingHistory(site=site, fold=fold)
    best_state, best_score, since_improvement = None, -np.inf, 0

    for epoch in range(config.max_epochs):
        started = time.time()
        model.train()
        running, seen = 0.0, 0
        for images, targets in train_loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device)
            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = masked_bce_loss(model(images), targets, pos_weight)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            running += float(loss) * len(images)
            seen += len(images)

        model.eval()
        val_running, val_seen = 0.0, 0
        scores, truths = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device, non_blocking=True), targets.to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(images)
                    loss = masked_bce_loss(logits, targets, pos_weight)
                val_running += float(loss) * len(images)
                val_seen += len(images)
                scores.append(torch.sigmoid(logits.float()).cpu().numpy())
                truths.append(targets.cpu().numpy())

        macro, _ = macro_auroc(np.concatenate(truths), np.concatenate(scores))
        record = EpochRecord(
            epoch=epoch,
            train_loss=running / max(1, seen),
            val_loss=val_running / max(1, val_seen),
            val_macro_auroc=macro,
            lr=optimiser.param_groups[0]["lr"],
            seconds=time.time() - started,
        )
        history.epochs.append(record)
        progress(
            f"  epoch {epoch:>2}  train {record.train_loss:.4f}  val {record.val_loss:.4f}  "
            f"macro-AUROC {macro:.4f}  ({record.seconds:.0f}s)"
        )

        if macro > best_score:
            best_score, history.best_epoch, since_improvement = macro, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            since_improvement += 1
            if since_improvement >= config.patience:
                history.stopped_early = True
                progress(f"  no improvement for {config.patience} epochs; stopping")
                break

    history.best_val_macro_auroc = best_score
    if best_state is None:
        raise TrainError(
            f"{site} fold {fold}: no epoch produced a scoreable validation "
            "macro-AUROC, so there is no best checkpoint to restore. This means no "
            "label had both classes present in validation; the fold cannot support "
            "model selection and must not be saved."
        )
    model.load_state_dict(best_state)

    if checkpoint_dir is not None:
        directory = Path(checkpoint_dir)
        directory.mkdir(parents=True, exist_ok=True)
        provenance = CheckpointProvenance(
            site=site, fold=fold,
            split_fingerprint=split_fingerprint,
            membership_fingerprint=membership_fingerprint,
            labels=list(config.labels),
            architecture=config.architecture,
            cohort_hash=cohort_hash,
            best_epoch=history.best_epoch,
            best_val_macro_auroc=float(history.best_val_macro_auroc),
            n_train=len(train_frame), n_val=len(val_frame),
        )
        save_checkpoint(model, provenance, directory, state=best_state)
        # Recording the checkpoint's provenance so a stale history cannot be quoted
        history.to_frame().assign(
            site=site, fold=fold, cohort_hash=cohort_hash,
            split_fingerprint=split_fingerprint,
            membership_fingerprint=membership_fingerprint,
        ).to_csv(directory / f"{site}_fold{fold}_history.csv", index=False)
        (directory / f"{site}_fold{fold}_config.json").write_text(
            json.dumps({k: str(v) for k, v in vars(config).items()}, indent=2)
        )

    return model, history


def rescore_difference(
    model,
    saved: pd.DataFrame,
    cohort: pd.DataFrame,
    cache_index,
    config: TrainConfig,
    *,
    n: int = 64,
    seed: int = 42,
    device: str | None = None,
) -> float:
    """Largest gap between saved scores and a fresh pass of ``model``, on a sample.

    Each patient's image comes from ``cohort``, not from ``saved``, so a score filed
    under the wrong patient is compared against that patient's own radiograph. This is
    the one check that ties a score file to a checkpoint: stamps and filenames say
    where scores should have come from, and only re-scoring shows that they did.

    Mixed precision and batching move scores slightly, so read this against a
    tolerance rather than zero.
    """
    labels = list(config.labels)
    sample = saved.sort_values("patient_id").sample(min(n, len(saved)), random_state=seed)
    frame = cohort[cohort["patient_id"].isin(sample["patient_id"])]
    if len(frame) != len(sample):
        raise TrainError(
            f"{len(sample)} sampled patient(s) matched {len(frame)} cohort rows; each "
            "must appear exactly once"
        )
    fresh = predict(model, frame, cache_index, config, device=device)
    paired = sample[["patient_id", *labels]].merge(
        fresh[["patient_id", *labels]], on="patient_id", suffixes=("_saved", "_fresh"))
    if paired.isna().any(axis=None):
        raise TrainError("a sampled patient has no score, so the comparison proves nothing")
    return float(max(
        (paired[f"{label}_saved"] - paired[f"{label}_fresh"]).abs().max() for label in labels
    ))


def predict(
    model,
    frame: pd.DataFrame,
    cache_index,
    config: TrainConfig,
    *,
    device: str | None = None,
) -> pd.DataFrame:
    """Score a set of patients with a trained model.

    Returns
    -------
    DataFrame
        ``patient_id``, ``image_id``, and one probability column per label. No
        augmentation is applied, so a patient's score is deterministic.
    """
    import torch

    if frame.empty:
        raise TrainError("no patients to score; check the fold's role assignment")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    dataset = CachedImageDataset(frame, cache_index, config.labels, train=False,
                                 config=config)
    loader = _loader(dataset, config, shuffle=False)

    scores = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=config.mixed_precision and device == "cuda"):
                logits = model(images)
            scores.append(torch.sigmoid(logits.float()).cpu().numpy())

    out = pd.DataFrame(np.concatenate(scores), columns=config.labels)
    out.insert(0, "image_id", frame["image_id"].to_numpy())
    out.insert(0, "patient_id", frame["patient_id"].to_numpy())
    return out


def training_config_from(cfg, labels: Iterable[str] | None = None) -> TrainConfig:
    """Build a :class:`TrainConfig` from the study configuration."""
    model_cfg = cfg.model
    augment = model_cfg.get("augmentation", {})
    return TrainConfig(
        labels=list(labels) if labels is not None else list(cfg.analysis_labels),
        architecture=model_cfg["architecture"],
        image_size=int(model_cfg["image_size"]),
        batch_size=int(model_cfg["batch_size"]),
        lr=float(model_cfg["lr"]),
        weight_decay=float(model_cfg["weight_decay"]),
        max_epochs=int(model_cfg["max_epochs"]),
        patience=int(model_cfg["early_stopping"]["patience"]),
        warmup_epochs=int(model_cfg.get("warmup_epochs", 1)),
        mixed_precision=bool(model_cfg.get("mixed_precision", True)),
        positive_weighting=bool(model_cfg.get("positive_weighting", True)),
        max_positive_weight=float(model_cfg.get("max_positive_weight", 20.0)),
        rotation_degrees=float(augment.get("rotation_degrees", 5)),
        translate_fraction=float(augment.get("translate_fraction", 0.05)),
        scale_range=tuple(augment.get("scale_range", (0.95, 1.05))),
        horizontal_flip=bool(augment.get("horizontal_flip", False)),
        seed=int(cfg.splits["seed"]),
    )
