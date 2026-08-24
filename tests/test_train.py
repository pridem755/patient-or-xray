from __future__ import annotations

import io
import zipfile

import pytest

pytest.importorskip("torch", reason="training tests need torch; CI runs the rest")
pytest.importorskip("torchvision")

import numpy as np
import pandas as pd
from PIL import Image

from pxr.data.cache import build_cache
from pxr.model.train import (
    CachedImageDataset,
    TrainConfig,
    TrainError,
    build_model,
    macro_auroc,
    masked_bce_loss,
    positive_weights,
    predict,
    train_fold,
)

LABELS = ["Cardiomegaly", "Edema", "Pneumothorax"]


@pytest.fixture
def cache(tmp_path):
    """A small cache of synthetic radiographs."""
    rng = np.random.default_rng(0)
    names = [f"img{i}.png" for i in range(60)]
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for name in names:
            buffer = io.BytesIO()
            Image.fromarray(rng.integers(0, 256, (224, 224), dtype=np.uint8),
                            mode="L").save(buffer, format="PNG")
            z.writestr(name, buffer.getvalue())
    return build_cache(tmp_path / "a.zip", [n[:-4] for n in names], tmp_path / "cache")


@pytest.fixture
def frame():
    rng = np.random.default_rng(1)
    data = {
        "patient_id": [f"p{i}" for i in range(60)],
        "image_id": [f"img{i}" for i in range(60)],
    }
    for label in LABELS:
        values = rng.binomial(1, 0.35, 60).astype(float)
        values[rng.random(60) < 0.15] = np.nan      # unrecorded labels
        data[label] = values
    return pd.DataFrame(data)


@pytest.fixture
def config():
    return TrainConfig(labels=LABELS, batch_size=8, max_epochs=2, patience=1,
                       num_workers=0, mixed_precision=False)


class TestConfig:
    def test_horizontal_flip_is_refused(self):
        """Flipping reverses laterality - the study's exposure is acquisition geometry."""
        with pytest.raises(TrainError, match="laterality"):
            TrainConfig(labels=LABELS, horizontal_flip=True)

    def test_empty_label_set_refused(self):
        with pytest.raises(TrainError, match="no labels"):
            TrainConfig(labels=[])


class TestMaskedLoss:
    def test_missing_labels_contribute_no_gradient(self):
        """Treating 'not mentioned' as negative is the assumption the cohort refused."""
        import torch

        logits = torch.zeros(4, 3, requires_grad=True)
        targets = torch.full((4, 3), float("nan"))
        targets[0, 0] = 1.0
        loss = masked_bce_loss(logits, targets)
        loss.backward()
        assert logits.grad[0, 0] != 0
        assert torch.allclose(logits.grad[1:], torch.zeros(3, 3))

    def test_loss_averages_over_observed_entries_only(self):
        import torch

        logits = torch.zeros(2, 2)
        dense = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
        sparse = torch.tensor([[1.0, float("nan")], [float("nan"), float("nan")]])
        assert abs(float(masked_bce_loss(logits, dense))
                   - float(masked_bce_loss(logits, sparse))) < 1e-6

    def test_all_missing_batch_returns_zero(self):
        import torch

        logits = torch.zeros(3, 3, requires_grad=True)
        loss = masked_bce_loss(logits, torch.full((3, 3), float("nan")))
        assert float(loss) == 0.0

    def test_positive_weight_raises_the_cost_of_missed_positives(self):
        import torch

        logits = torch.full((8, 1), -3.0)          # confident negatives
        targets = torch.ones(8, 1)                  # all actually positive
        plain = float(masked_bce_loss(logits, targets))
        weighted = float(masked_bce_loss(logits, targets, torch.tensor([5.0])))
        assert weighted > plain


class TestPositiveWeights:
    def test_rare_labels_get_larger_weights(self):
        labels = np.zeros((1000, 2))
        labels[:500, 0] = 1        # 50% prevalence
        labels[:10, 1] = 1         # 1% prevalence
        weights = positive_weights(labels)
        assert weights[1] > weights[0]

    def test_weights_are_capped(self):
        """An unbounded weight on a 0.2% label swamps every other label's gradient."""
        labels = np.zeros((10000, 1))
        labels[:5, 0] = 1
        assert positive_weights(labels, cap=20.0)[0] == 20.0

    def test_missing_entries_are_excluded_from_the_counts(self):
        labels = np.full((100, 1), np.nan)
        labels[:20, 0] = 1
        labels[20:40, 0] = 0
        assert positive_weights(labels)[0] == pytest.approx(1.0)

    def test_label_without_positives_keeps_weight_one(self):
        assert positive_weights(np.zeros((50, 1)))[0] == 1.0

    def test_weights_are_floored_at_one(self):
        """Mention-based labels can hold more positives than explicit negatives.

        Atelectasis at MIMIC has thousands of positives against a handful of recorded
        negatives; an unfloored ratio would be about 0.003, multiplying the
        positive-class loss by almost zero so the label could never be learned.
        """
        labels = np.full((10000, 1), np.nan)
        labels[:7877] = 1.0
        labels[7877:7900] = 0.0
        assert positive_weights(labels)[0] == 1.0

    def test_weighting_never_penalises_a_common_label(self):
        """Weighting raises the cost of missing rare positives; it must not lower it."""
        labels = np.zeros((1000, 1))
        labels[:900] = 1.0          # 90% positive
        assert positive_weights(labels)[0] >= 1.0

    def test_a_floored_weight_still_trains_the_label(self):
        """A weight of zero would silently remove a label from the loss."""
        import torch

        logits = torch.zeros(8, 1, requires_grad=True)
        targets = torch.ones(8, 1)
        labels = np.full((100, 1), np.nan)
        labels[:90] = 1.0
        labels[90:92] = 0.0
        weight = torch.tensor(positive_weights(labels))
        masked_bce_loss(logits, targets, weight).backward()
        assert logits.grad.abs().sum() > 0


class TestMacroAuroc:
    def test_perfect_ranking_scores_one(self):
        truth = np.array([[0.0], [0.0], [1.0], [1.0]])
        score = np.array([[0.1], [0.2], [0.8], [0.9]])
        macro, _ = macro_auroc(truth, score)
        assert macro == pytest.approx(1.0)

    def test_single_class_labels_are_skipped_not_scored_as_zero(self):
        """A fold missing a rare label's positives should be visible, not averaged in."""
        truth = np.array([[0.0, 1.0], [1.0, 1.0]])
        score = np.array([[0.2, 0.5], [0.8, 0.6]])
        macro, per_label = macro_auroc(truth, score)
        assert np.isnan(per_label[1])
        assert macro == pytest.approx(1.0)

    def test_missing_targets_are_excluded(self):
        truth = np.array([[0.0], [1.0], [np.nan]])
        score = np.array([[0.1], [0.9], [0.5]])
        macro, _ = macro_auroc(truth, score)
        assert macro == pytest.approx(1.0)


class TestDataset:
    def test_returns_three_channel_normalised_images(self, frame, cache, config):
        dataset = CachedImageDataset(frame, cache, LABELS, train=False, config=config)
        image, targets = dataset[0]
        assert image.shape == (3, 224, 224)
        assert targets.shape == (3,)

    def test_evaluation_is_deterministic(self, frame, cache, config):
        """Validation and test metrics must not move because of augmentation."""
        import torch

        dataset = CachedImageDataset(frame, cache, LABELS, train=False, config=config)
        assert torch.equal(dataset[0][0], dataset[0][0])

    def test_training_augmentation_perturbs_the_image(self, frame, cache, config):
        import torch

        dataset = CachedImageDataset(frame, cache, LABELS, train=True, config=config)
        torch.manual_seed(0)
        first = dataset[0][0]
        torch.manual_seed(1)
        assert not torch.equal(first, dataset[0][0])

    def test_missing_labels_survive_as_nan(self, frame, cache, config):
        import torch

        frame = frame.copy()
        frame.loc[0, "Cardiomegaly"] = np.nan
        dataset = CachedImageDataset(frame, cache, LABELS, train=False, config=config)
        assert torch.isnan(dataset[0][1][0])


class TestModel:
    def test_head_matches_the_label_count(self):
        import torch

        model = build_model("densenet121", 8, pretrained=False)
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 8)

    def test_unsupported_architecture_raises(self):
        with pytest.raises(TrainError, match="unsupported architecture"):
            build_model("inception_v99", 3)


class TestTrainFold:
    def test_overlapping_patients_raise(self, frame, cache, config):
        """Validation chooses the stopping point; sharing patients would leak it."""
        with pytest.raises(TrainError, match="both train and validation"):
            train_fold(frame, frame, cache, config, site="test", fold=0)

    def test_training_runs_and_records_history(self, frame, cache, config, monkeypatch):
        monkeypatch.setattr("pxr.model.train.build_model",
                            lambda a, n, pretrained=True: build_model(a, n, pretrained=False))
        model, history = train_fold(frame.iloc[:40], frame.iloc[40:], cache, config,
                                    site="test", fold=0, progress=lambda _: None)
        assert len(history.epochs) >= 1
        assert history.best_epoch >= 0
        assert not np.isnan(history.best_val_macro_auroc)

    def test_checkpoint_and_history_are_written(self, frame, cache, config, tmp_path,
                                                monkeypatch):
        monkeypatch.setattr("pxr.model.train.build_model",
                            lambda a, n, pretrained=True: build_model(a, n, pretrained=False))
        train_fold(frame.iloc[:40], frame.iloc[40:], cache, config, site="test", fold=2,
                   checkpoint_dir=tmp_path / "ckpt", progress=lambda _: None)
        assert (tmp_path / "ckpt" / "test_fold2.pt").exists()
        assert (tmp_path / "ckpt" / "test_fold2_history.csv").exists()
        assert (tmp_path / "ckpt" / "test_fold2_config.json").exists()

    def test_returns_the_best_epoch_not_the_last(self, frame, cache, config, monkeypatch):
        monkeypatch.setattr("pxr.model.train.build_model",
                            lambda a, n, pretrained=True: build_model(a, n, pretrained=False))
        _, history = train_fold(frame.iloc[:40], frame.iloc[40:], cache, config,
                                site="test", fold=0, progress=lambda _: None)
        scores = [e.val_macro_auroc for e in history.epochs]
        assert history.best_val_macro_auroc == pytest.approx(max(scores))


class TestPredict:
    def test_one_row_per_patient_with_a_column_per_label(self, frame, cache, config):
        model = build_model("densenet121", len(LABELS), pretrained=False)
        out = predict(model, frame.iloc[:16], cache, config)
        assert len(out) == 16
        assert list(out.columns) == ["patient_id", "image_id", *LABELS]

    def test_scores_are_probabilities(self, frame, cache, config):
        model = build_model("densenet121", len(LABELS), pretrained=False)
        out = predict(model, frame.iloc[:16], cache, config)
        assert ((out[LABELS] >= 0) & (out[LABELS] <= 1)).all().all()

    def test_prediction_is_deterministic(self, frame, cache, config):
        model = build_model("densenet121", len(LABELS), pretrained=False)
        a = predict(model, frame.iloc[:8], cache, config)
        b = predict(model, frame.iloc[:8], cache, config)
        pd.testing.assert_frame_equal(a, b)

    def test_identifiers_align_with_the_input_order(self, frame, cache, config):
        model = build_model("densenet121", len(LABELS), pretrained=False)
        subset = frame.iloc[[5, 1, 9]]
        out = predict(model, subset, cache, config)
        assert list(out["patient_id"]) == list(subset["patient_id"])


class TestCheckpointProvenance:
    """A checkpoint must prove which patients it trained on."""

    def _provenance(self, **overrides):
        from pxr.model.train import CheckpointProvenance

        base = dict(
            site="chexpert", fold=0,
            split_fingerprint="aaaaaaaaaaaaaaaa",
            membership_fingerprint="bbbbbbbbbbbbbbbb",
            labels=list(LABELS), architecture="densenet121",
            cohort_hash="6d409398c48a", best_epoch=4,
            best_val_macro_auroc=0.8458, n_train=100, n_val=20,
        )
        base.update(overrides)
        return CheckpointProvenance(**base)

    def _saved(self, tmp_path, **overrides):
        from pxr.model.train import save_checkpoint

        model = build_model("densenet121", len(LABELS), pretrained=False)
        return save_checkpoint(model, self._provenance(**overrides), tmp_path)

    def test_the_matching_partition_loads(self, tmp_path):
        from pxr.model.train import load_checkpoint

        path = self._saved(tmp_path)
        model, provenance = load_checkpoint(
            path, len(LABELS), "densenet121",
            split_fingerprint="aaaaaaaaaaaaaaaa",
            membership_fingerprint="bbbbbbbbbbbbbbbb")
        assert model is not None
        assert provenance.best_val_macro_auroc == pytest.approx(0.8458)

    def test_a_different_fold_assignment_is_refused(self, tmp_path):
        from pxr.model.train import load_checkpoint

        path = self._saved(tmp_path)
        with pytest.raises(TrainError, match="fold mapping"):
            load_checkpoint(path, len(LABELS), "densenet121",
                            split_fingerprint="zzzzzzzzzzzzzzzz")

    def test_a_different_validation_split_is_refused(self, tmp_path):
        """Folds can match while the stopping epoch was chosen elsewhere."""
        from pxr.model.train import load_checkpoint

        path = self._saved(tmp_path)
        with pytest.raises(TrainError, match="train/validation"):
            load_checkpoint(path, len(LABELS), "densenet121",
                            split_fingerprint="aaaaaaaaaaaaaaaa",
                            membership_fingerprint="zzzzzzzzzzzzzzzz")

    def test_a_different_cohort_is_refused(self, tmp_path):
        from pxr.model.train import load_checkpoint

        path = self._saved(tmp_path)
        with pytest.raises(TrainError, match="cohort"):
            load_checkpoint(path, len(LABELS), "densenet121",
                            split_fingerprint="aaaaaaaaaaaaaaaa",
                            membership_fingerprint="bbbbbbbbbbbbbbbb",
                            cohort_hash="ffffffffffff")

    def test_a_checkpoint_without_provenance_is_refused(self, tmp_path):
        """Legacy files cannot be shown to be out-of-fold for anyone."""
        import torch

        from pxr.model.train import load_checkpoint

        model = build_model("densenet121", len(LABELS), pretrained=False)
        path = tmp_path / "legacy_fold0.pt"
        torch.save(model.state_dict(), path)
        with pytest.raises(TrainError, match="no provenance"):
            load_checkpoint(path, len(LABELS), "densenet121",
                            split_fingerprint="aaaaaaaaaaaaaaaa")

    def test_a_legacy_checkpoint_can_be_loaded_deliberately(self, tmp_path):
        """Refusal is the default but can be waived explicitly."""
        import torch

        from pxr.model.train import load_checkpoint

        model = build_model("densenet121", len(LABELS), pretrained=False)
        path = tmp_path / "legacy_fold0.pt"
        torch.save(model.state_dict(), path)
        loaded, provenance = load_checkpoint(
            path, len(LABELS), "densenet121", require_provenance=False)
        assert loaded is not None and provenance is None

    def test_omitting_the_fingerprint_skips_the_check(self, tmp_path):
        """A plain load stays possible; the fingerprint is what protects."""
        from pxr.model.train import load_checkpoint

        path = self._saved(tmp_path)
        model, provenance = load_checkpoint(path, len(LABELS), "densenet121")
        assert provenance.site == "chexpert"

    def test_a_missing_file_raises(self, tmp_path):
        from pxr.model.train import load_checkpoint

        with pytest.raises(TrainError, match="no checkpoint"):
            load_checkpoint(tmp_path / "absent.pt", len(LABELS), "densenet121")

    def test_weights_and_provenance_travel_in_one_file(self, tmp_path):
        """A sidecar could be deleted while the weights still load."""
        path = self._saved(tmp_path)
        assert path.exists()
        assert not list(tmp_path.glob("*_provenance.json"))

    def test_train_fold_records_the_fingerprints(self, frame, cache, config,
                                                 tmp_path, monkeypatch):
        from pxr.model.train import load_checkpoint

        monkeypatch.setattr("pxr.model.train.build_model",
                            lambda a, n, pretrained=True: build_model(a, n, pretrained=False))
        train_fold(frame.iloc[:40], frame.iloc[40:], cache, config,
                   site="test", fold=1, checkpoint_dir=tmp_path,
                   split_fingerprint="1234567890abcdef",
                   membership_fingerprint="fedcba0987654321",
                   cohort_hash="deadbeefcafe",
                   progress=lambda _: None)
        _, provenance = load_checkpoint(
            tmp_path / "test_fold1.pt", len(config.labels), config.architecture,
            split_fingerprint="1234567890abcdef",
            membership_fingerprint="fedcba0987654321")
        assert provenance.cohort_hash == "deadbeefcafe"
        assert provenance.labels == list(config.labels)

    def test_train_fold_warns_when_no_fingerprint_is_given(self, frame, cache, config,
                                                           tmp_path, monkeypatch):
        monkeypatch.setattr("pxr.model.train.build_model",
                            lambda a, n, pretrained=True: build_model(a, n, pretrained=False))
        messages = []
        train_fold(frame.iloc[:40], frame.iloc[40:], cache, config,
                   site="test", fold=2, checkpoint_dir=tmp_path,
                   progress=messages.append)
        assert any("no split fingerprint" in m for m in messages)