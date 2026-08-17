"""Reusable model evaluation and diagnostic inference for the central dashboard.

This module reproduces the working logic from:
- test_model_clinic1.py / test_model_clinic2.py / test_model_clinic3.py
- test_model_fed.py
- test_model.py

The Streamlit frontend imports this module and only renders the returned results.
All filesystem locations can be overridden through environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable
import os

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


APP_DIR = Path(__file__).resolve().parent
DEFAULT_CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Portable defaults: checkpoints live with this central-server entity.
# Evaluation data stays external/mountable and can be overridden in Docker.
DEFAULT_MODEL_DIR = Path(
    os.getenv("FL_MODEL_DIR", str(APP_DIR / "model"))
).expanduser().resolve()
DEFAULT_TEST_IMAGE_DIR = Path(
    os.getenv("FL_TEST_IMAGE_DIR", str(APP_DIR / "test_data"))
).expanduser().resolve()
DEFAULT_TEST_METADATA_PATH = Path(
    os.getenv("FL_TEST_METADATA_PATH", str(APP_DIR / "test_metadata.csv"))
).expanduser().resolve()

DEFAULT_BATCH_SIZE = max(1, int(os.getenv("FL_EVALUATION_BATCH_SIZE", "32")))
DEFAULT_IMAGE_SIZE = max(32, int(os.getenv("FL_EVALUATION_IMAGE_SIZE", "224")))
DEFAULT_NUM_WORKERS = max(0, int(os.getenv("FL_EVALUATION_NUM_WORKERS", "0")))

# Fixed cancer-risk thresholds calibrated separately for each trained model.
# The central dashboard selects the correct pair from the checkpoint filename.
CENTRALIZED_AKIEC_THRESHOLD = float(
    os.getenv("FL_CENTRALIZED_AKIEC_THRESHOLD", "0.211358")
)
CENTRALIZED_MEL_THRESHOLD = float(
    os.getenv("FL_CENTRALIZED_MEL_THRESHOLD", "0.095387")
)
CLINIC_1_AKIEC_THRESHOLD = float(os.getenv("FL_CLINIC_1_AKIEC_THRESHOLD", "0.025250"))
CLINIC_1_MEL_THRESHOLD = float(os.getenv("FL_CLINIC_1_MEL_THRESHOLD", "0.049159"))
CLINIC_2_AKIEC_THRESHOLD = float(os.getenv("FL_CLINIC_2_AKIEC_THRESHOLD", "0.079176"))
CLINIC_2_MEL_THRESHOLD = float(os.getenv("FL_CLINIC_2_MEL_THRESHOLD", "0.235406"))
CLINIC_3_AKIEC_THRESHOLD = float(os.getenv("FL_CLINIC_3_AKIEC_THRESHOLD", "0.049005"))
CLINIC_3_MEL_THRESHOLD = float(os.getenv("FL_CLINIC_3_MEL_THRESHOLD", "0.116027"))
FEDERATED_AKIEC_THRESHOLD = float(
    os.getenv("FL_FEDERATED_AKIEC_THRESHOLD", "0.183013")
)
FEDERATED_MEL_THRESHOLD = float(
    os.getenv("FL_FEDERATED_MEL_THRESHOLD", "0.098734")
)

# Generic fallback for an unrecognized checkpoint. Known checkpoints are resolved
# through thresholds_for_checkpoint() before evaluation/inference.
DEFAULT_AKIEC_THRESHOLD = CENTRALIZED_AKIEC_THRESHOLD
DEFAULT_MEL_THRESHOLD = CENTRALIZED_MEL_THRESHOLD

SUPPORTED_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


class FocalLoss(nn.Module):
    """Focal loss matching the working evaluation scripts."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.reduction = reduction
        self.cross_entropy = nn.CrossEntropyLoss(weight=weight, reduction="none")

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy = self.cross_entropy(inputs, targets)
        probability = torch.exp(-cross_entropy)
        focal = ((1.0 - probability) ** self.gamma) * cross_entropy
        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


class SkinCNNModel(nn.Module):
    """ResNet18 architecture used by the supplied test scripts/checkpoints."""

    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        # weights=None avoids an unnecessary internet download. Loading the saved
        # state dictionary replaces every parameter, while preserving the exact
        # ResNet18 architecture used by the working scripts.
        self.cnn = models.resnet18(weights=None)
        for parameter in self.cnn.parameters():
            parameter.requires_grad = True
        self.cnn.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.cnn(image)


class HAM10000TestDataset(Dataset):
    """HAM10000 test dataset with robust image-extension handling."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str | Path,
        transform,
        class_names: Iterable[str],
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.class_names = [str(name).strip().lower() for name in class_names]
        self.class_to_idx = {
            class_name: index for index, class_name in enumerate(self.class_names)
        }

        required_columns = {"image_id", "dx"}
        missing = required_columns.difference(self.dataframe.columns)
        if missing:
            raise ValueError(f"Test metadata is missing columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.dataframe)

    def _resolve_image(self, image_id: str) -> Path:
        image_id = image_id.strip()
        direct_path = self.image_dir / image_id
        if direct_path.is_file():
            return direct_path

        stem = Path(image_id).stem
        for suffix in SUPPORTED_IMAGE_SUFFIXES:
            candidate = self.image_dir / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate

        raise FileNotFoundError(
            f"Image not found for '{image_id}' inside {self.image_dir}"
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.dataframe.iloc[int(index)]
        image_path = self._resolve_image(str(row["image_id"]))
        label_name = str(row["dx"]).strip().lower()
        if label_name not in self.class_to_idx:
            raise ValueError(
                f"Unknown label '{label_name}' in test metadata. "
                f"Checkpoint classes: {self.class_names}"
            )

        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(self.class_to_idx[label_name], dtype=torch.long)
        return image, label


def build_test_transform(image_size: int = DEFAULT_IMAGE_SIZE):
    """Validation transform shared by clinic, federated, and centralized tests."""

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def _torch_load(path: str | Path, device: torch.device) -> Any:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _to_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _validate_threshold(name: str, value: float) -> float:
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0, received {threshold}.")
    return threshold


def cancer_threshold_decision(
    probability_map: dict[str, float],
    akiec_threshold: float = DEFAULT_AKIEC_THRESHOLD,
    mel_threshold: float = DEFAULT_MEL_THRESHOLD,
) -> dict[str, Any]:
    """Apply the AKIEC-or-MEL cancer-risk rule from test_model.py.

    This is a research-only thresholding rule, not a medical diagnosis.
    """

    akiec_threshold = _validate_threshold("AKIEC threshold", akiec_threshold)
    mel_threshold = _validate_threshold("MEL threshold", mel_threshold)
    akiec_probability = float(probability_map.get("akiec", 0.0))
    mel_probability = float(probability_map.get("mel", 0.0))

    triggered_classes: list[str] = []
    if akiec_probability >= akiec_threshold:
        triggered_classes.append("akiec")
    if mel_probability >= mel_threshold:
        triggered_classes.append("mel")

    return {
        "flagged": bool(triggered_classes),
        "triggered_classes": triggered_classes,
        "akiec_probability": akiec_probability,
        "mel_probability": mel_probability,
        "akiec_threshold": akiec_threshold,
        "mel_threshold": mel_threshold,
        "rule": "P(akiec) >= AKIEC threshold OR P(mel) >= MEL threshold",
    }


def threshold_adjusted_prediction(
    probability_map: dict[str, float],
    raw_predicted_class: str,
    akiec_threshold: float = DEFAULT_AKIEC_THRESHOLD,
    mel_threshold: float = DEFAULT_MEL_THRESHOLD,
) -> dict[str, Any]:
    """Return the final seven-class prediction after threshold override.

    Rule requested for the dashboard:
    1. Keep the raw seven-class argmax prediction when neither threshold is met.
    2. When AKIEC or MEL reaches its configured threshold, override the final
       prediction to whichever of AKIEC and MEL has the higher raw probability.

    The raw prediction is retained separately so threshold-adjusted results can
    be compared fairly against the model's original argmax behaviour.
    """

    decision = cancer_threshold_decision(
        probability_map,
        akiec_threshold=akiec_threshold,
        mel_threshold=mel_threshold,
    )
    raw_class = str(raw_predicted_class).strip().lower()

    if decision["flagged"]:
        # Follow the requested rule literally: once either threshold is reached,
        # select AKIEC or MEL using the larger of their two raw probabilities.
        threshold_class = (
            "mel"
            if decision["mel_probability"] > decision["akiec_probability"]
            else "akiec"
        )
    else:
        threshold_class = raw_class

    return {
        **decision,
        "raw_predicted_class": raw_class,
        "threshold_predicted_class": threshold_class,
        "prediction_overridden": threshold_class != raw_class,
        "selection_rule": (
            "If either threshold is reached, choose the higher of "
            "P(akiec) and P(mel); otherwise keep seven-class argmax."
        ),
    }


def checkpoint_kind_from_name(path: str | Path) -> str:
    """Classify a checkpoint using the naming conventions in the test scripts."""

    name = Path(path).name.lower()
    if any(token in name for token in ("federated", "fedprox", "global_model")):
        return "federated"
    if "clinic_" in name or "local" in name:
        return "clinic"
    if any(token in name for token in ("fusion_model", "centralized", "central")):
        return "centralized"
    return "checkpoint"


def thresholds_for_checkpoint(checkpoint_path: str | Path) -> tuple[float, float]:
    """Return the fixed AKIEC/MEL thresholds for a specific model checkpoint.

    The filename is used because the central dashboard can evaluate centralized,
    federated, and clinic-local checkpoints from the same models directory.
    """

    name = Path(checkpoint_path).name.lower()

    if "clinic_1" in name or "clinic1" in name:
        return CLINIC_1_AKIEC_THRESHOLD, CLINIC_1_MEL_THRESHOLD
    if "clinic_2" in name or "clinic2" in name:
        return CLINIC_2_AKIEC_THRESHOLD, CLINIC_2_MEL_THRESHOLD
    if "clinic_3" in name or "clinic3" in name:
        return CLINIC_3_AKIEC_THRESHOLD, CLINIC_3_MEL_THRESHOLD
    if any(token in name for token in ("federated", "fedprox", "global_model")):
        return FEDERATED_AKIEC_THRESHOLD, FEDERATED_MEL_THRESHOLD
    if any(token in name for token in ("fusion_model", "centralized", "central")):
        return CENTRALIZED_AKIEC_THRESHOLD, CENTRALIZED_MEL_THRESHOLD

    return DEFAULT_AKIEC_THRESHOLD, DEFAULT_MEL_THRESHOLD


def _checkpoint_kind(path: Path, checkpoint: Any) -> str:
    if isinstance(checkpoint, dict) and isinstance(
        checkpoint.get("global_model_state_dict"), dict
    ):
        return "federated"
    return checkpoint_kind_from_name(path)


def _extract_state_dict(checkpoint: Any, kind: str) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary.")

    if kind == "federated":
        state_dict = checkpoint.get(
            "global_model_state_dict", checkpoint.get("model_state_dict")
        )
    else:
        state_dict = checkpoint.get("model_state_dict")

    if state_dict is None:
        # Support a raw state dictionary as a defensive fallback.
        if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            state_dict = checkpoint
        else:
            raise KeyError(
                "Checkpoint does not contain the expected model state dictionary."
            )
    if not isinstance(state_dict, dict):
        raise ValueError("The model state dictionary is not a dictionary.")

    cleaned: dict[str, torch.Tensor] = {}
    for original_key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = str(original_key)
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix) :]

        # test_model_fed.py explicitly adds the cnn. prefix when absent.
        if kind == "federated" and not key.startswith("cnn."):
            key = f"cnn.{key}"
        cleaned[key] = value

    if not cleaned:
        raise ValueError("The model state dictionary contains no tensor parameters.")
    return cleaned


def _checkpoint_class_names(checkpoint: Any) -> list[str]:
    if isinstance(checkpoint, dict):
        names = checkpoint.get("label_classes")
        if names is not None:
            normalized = [str(name).strip().lower() for name in list(names)]
            if normalized:
                return normalized
    return DEFAULT_CLASS_NAMES.copy()


def _checkpoint_best_f1(checkpoint: Any, kind: str) -> float:
    if not isinstance(checkpoint, dict):
        return 0.0
    if kind == "federated":
        value = checkpoint.get(
            "best_global_macro_f1",
            checkpoint.get("best_macro_f1", checkpoint.get("best_f1", 0.0)),
        )
    else:
        value = checkpoint.get("best_f1", checkpoint.get("best_macro_f1", 0.0))
    return _to_float(value)


def _checkpoint_class_weights(
    checkpoint: Any,
    device: torch.device,
    expected_classes: int,
) -> torch.Tensor | None:
    if not isinstance(checkpoint, dict) or "class_weights" not in checkpoint:
        return None
    weights = torch.as_tensor(
        checkpoint["class_weights"], dtype=torch.float32, device=device
    ).flatten()
    if weights.numel() != expected_classes:
        raise ValueError(
            "Checkpoint class_weights length does not match label_classes: "
            f"{weights.numel()} versus {expected_classes}."
        )
    return weights


@dataclass
class LoadedCheckpoint:
    path: Path
    kind: str
    model: nn.Module
    device: torch.device
    checkpoint: dict[str, Any]
    class_names: list[str]
    criterion: nn.Module
    class_weights_used: bool
    best_f1: float
    transform: Any


@lru_cache(maxsize=8)
def _load_checkpoint_cached(
    path_string: str,
    modified_time: float,
    device_name: str,
    image_size: int,
) -> LoadedCheckpoint:
    del modified_time  # cache invalidation key
    path = Path(path_string)
    device = torch.device(device_name)
    checkpoint = _torch_load(path, device)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary.")

    kind = _checkpoint_kind(path, checkpoint)
    class_names = _checkpoint_class_names(checkpoint)
    model = SkinCNNModel(num_classes=len(class_names)).to(device)
    state_dict = _extract_state_dict(checkpoint, kind)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Clinic and centralized test scripts use saved class weights. The federated
    # test script intentionally evaluates with unweighted focal loss.
    class_weights = None
    if kind != "federated":
        class_weights = _checkpoint_class_weights(
            checkpoint, device, expected_classes=len(class_names)
        )
    criterion = FocalLoss(weight=class_weights, gamma=2.0)

    return LoadedCheckpoint(
        path=path,
        kind=kind,
        model=model,
        device=device,
        checkpoint=checkpoint,
        class_names=class_names,
        criterion=criterion,
        class_weights_used=class_weights is not None,
        best_f1=_checkpoint_best_f1(checkpoint, kind),
        transform=build_test_transform(image_size),
    )


def load_checkpoint(
    checkpoint_path: str | Path,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> LoadedCheckpoint:
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file missing: {path}")
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return _load_checkpoint_cached(
        str(path), path.stat().st_mtime, device_name, int(image_size)
    )


def _validate_test_paths(metadata_path: Path, image_dir: Path) -> None:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Test metadata CSV missing: {metadata_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Test image directory missing: {image_dir}")


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    test_metadata_path: str | Path = DEFAULT_TEST_METADATA_PATH,
    test_image_dir: str | Path = DEFAULT_TEST_IMAGE_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    image_size: int = DEFAULT_IMAGE_SIZE,
    akiec_threshold: float | None = None,
    mel_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate a clinic, federated, or centralized checkpoint.

    The evaluator branch is selected from the checkpoint structure/name and follows
    the corresponding working test script.
    """

    metadata_path = Path(test_metadata_path).expanduser().resolve()
    image_dir = Path(test_image_dir).expanduser().resolve()
    _validate_test_paths(metadata_path, image_dir)

    default_akiec, default_mel = thresholds_for_checkpoint(checkpoint_path)
    if akiec_threshold is None:
        akiec_threshold = default_akiec
    if mel_threshold is None:
        mel_threshold = default_mel

    bundle = load_checkpoint(checkpoint_path, image_size=image_size)
    dataframe = pd.read_csv(metadata_path)
    if dataframe.empty:
        raise ValueError("The test metadata contains no rows.")

    dataset = HAM10000TestDataset(
        dataframe=dataframe,
        image_dir=image_dir,
        transform=bundle.transform,
        class_names=bundle.class_names,
    )
    effective_batch_size = min(max(1, int(batch_size)), len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=False,
        num_workers=max(0, int(num_workers)),
        pin_memory=bundle.device.type == "cuda",
        drop_last=False,
    )

    total_loss = 0.0
    all_true: list[int] = []
    all_predicted: list[int] = []
    all_probabilities: list[list[float]] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(bundle.device, non_blocking=True)
            labels = labels.to(bundle.device, non_blocking=True)
            outputs = bundle.model(images)
            loss = bundle.criterion(outputs, labels)
            total_loss += float(loss.detach().cpu().item()) * images.size(0)

            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            all_true.extend(labels.detach().cpu().tolist())
            all_predicted.extend(predictions.detach().cpu().tolist())
            all_probabilities.extend(probabilities.detach().cpu().tolist())

    labels_range = list(range(len(bundle.class_names)))
    average_loss = total_loss / len(dataset)
    accuracy = accuracy_score(all_true, all_predicted)
    macro_f1 = f1_score(
        all_true,
        all_predicted,
        labels=labels_range,
        average="macro",
        zero_division=0,
    )
    report = classification_report(
        all_true,
        all_predicted,
        labels=labels_range,
        target_names=bundle.class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(all_true, all_predicted, labels=labels_range)

    result: dict[str, Any] = {
        "checkpoint_path": str(bundle.path),
        "checkpoint_name": bundle.path.name,
        "checkpoint_type": bundle.kind,
        "architecture": "ResNet18",
        "device": str(bundle.device),
        "class_names": bundle.class_names,
        "class_weights_used": bundle.class_weights_used,
        "saved_best_f1": bundle.best_f1,
        "test_samples": len(dataset),
        "loss": float(average_loss),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "akiec_f1": float(report.get("akiec", {}).get("f1-score", 0.0)),
        "mel_f1": float(report.get("mel", {}).get("f1-score", 0.0)),
        "akiec_recall": float(report.get("akiec", {}).get("recall", 0.0)),
        "mel_recall": float(report.get("mel", {}).get("recall", 0.0)),
        "report": report,
        "confusion_matrix": matrix.tolist(),
        "threshold_adjusted": None,
        "binary": None,
    }

    # Apply the cancer-risk threshold analysis to every selected checkpoint.
    # The exact AKIEC-or-MEL rule and defaults come from test_model.py. Applying
    # it across clinic, federated, and centralized models enables a fair binary
    # threshold comparison while preserving each model's own loading/loss branch.
    akiec_threshold = _validate_threshold("AKIEC threshold", akiec_threshold)
    mel_threshold = _validate_threshold("MEL threshold", mel_threshold)
    class_to_idx = {
        class_name: index for index, class_name in enumerate(bundle.class_names)
    }
    if "akiec" not in class_to_idx or "mel" not in class_to_idx:
        raise ValueError(
            "Cancer threshold evaluation requires AKIEC and MEL classes."
        )
    akiec_index = class_to_idx["akiec"]
    mel_index = class_to_idx["mel"]
    malignant_indices = {akiec_index, mel_index}

    binary_true: list[int] = []
    binary_predicted: list[int] = []
    threshold_adjusted_predicted: list[int] = []
    threshold_trigger_count = 0
    threshold_override_count = 0

    for probability_vector, true_label, raw_prediction in zip(
        all_probabilities, all_true, all_predicted
    ):
        probability_map = {
            class_name: float(probability_vector[index])
            for index, class_name in enumerate(bundle.class_names)
        }
        threshold_decision = threshold_adjusted_prediction(
            probability_map,
            raw_predicted_class=bundle.class_names[raw_prediction],
            akiec_threshold=akiec_threshold,
            mel_threshold=mel_threshold,
        )

        if threshold_decision["flagged"]:
            threshold_trigger_count += 1
        if threshold_decision["prediction_overridden"]:
            threshold_override_count += 1

        adjusted_class = threshold_decision["threshold_predicted_class"]
        threshold_adjusted_predicted.append(class_to_idx[adjusted_class])
        binary_predicted.append(int(threshold_decision["flagged"]))
        binary_true.append(int(true_label in malignant_indices))

    # Separate seven-class result after applying the threshold override.
    adjusted_accuracy = accuracy_score(all_true, threshold_adjusted_predicted)
    adjusted_macro_f1 = f1_score(
        all_true,
        threshold_adjusted_predicted,
        labels=labels_range,
        average="macro",
        zero_division=0,
    )
    adjusted_report = classification_report(
        all_true,
        threshold_adjusted_predicted,
        labels=labels_range,
        target_names=bundle.class_names,
        output_dict=True,
        zero_division=0,
    )
    adjusted_matrix = confusion_matrix(
        all_true, threshold_adjusted_predicted, labels=labels_range
    )

    adjusted_akiec_f1 = float(
        adjusted_report.get("akiec", {}).get("f1-score", 0.0)
    )
    adjusted_mel_f1 = float(
        adjusted_report.get("mel", {}).get("f1-score", 0.0)
    )
    adjusted_akiec_recall = float(
        adjusted_report.get("akiec", {}).get("recall", 0.0)
    )
    adjusted_mel_recall = float(
        adjusted_report.get("mel", {}).get("recall", 0.0)
    )

    result["threshold_adjusted"] = {
        "accuracy": float(adjusted_accuracy),
        "macro_f1": float(adjusted_macro_f1),
        "akiec_f1": adjusted_akiec_f1,
        "mel_f1": adjusted_mel_f1,
        "akiec_recall": adjusted_akiec_recall,
        "mel_recall": adjusted_mel_recall,
        "accuracy_delta": float(adjusted_accuracy - accuracy),
        "macro_f1_delta": float(adjusted_macro_f1 - macro_f1),
        "akiec_f1_delta": float(
            adjusted_akiec_f1 - result["akiec_f1"]
        ),
        "mel_f1_delta": float(adjusted_mel_f1 - result["mel_f1"]),
        "akiec_recall_delta": float(
            adjusted_akiec_recall - result["akiec_recall"]
        ),
        "mel_recall_delta": float(
            adjusted_mel_recall - result["mel_recall"]
        ),
        "report": adjusted_report,
        "confusion_matrix": adjusted_matrix.tolist(),
        "threshold_trigger_count": int(threshold_trigger_count),
        "threshold_trigger_rate": float(threshold_trigger_count / len(dataset)),
        "prediction_override_count": int(threshold_override_count),
        "prediction_override_rate": float(threshold_override_count / len(dataset)),
        "akiec_threshold": akiec_threshold,
        "mel_threshold": mel_threshold,
        "rule": (
            "If P(akiec) reaches its threshold OR P(mel) reaches its threshold, "
            "replace seven-class argmax with whichever of AKIEC and MEL has the "
            "higher probability."
        ),
    }

    # Keep the original binary malignant-vs-benign threshold analysis separate.
    binary_report = classification_report(
        binary_true,
        binary_predicted,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        output_dict=True,
        zero_division=0,
    )
    binary_matrix = confusion_matrix(binary_true, binary_predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(binary_matrix[0, 0]),
        int(binary_matrix[0, 1]),
        int(binary_matrix[1, 0]),
        int(binary_matrix[1, 1]),
    )
    result["binary"] = {
        "accuracy": float(accuracy_score(binary_true, binary_predicted)),
        "f1": float(
            f1_score(binary_true, binary_predicted, average="binary", zero_division=0)
        ),
        "sensitivity": float(
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative)
            else 0.0
        ),
        "specificity": float(
            true_negative / (true_negative + false_positive)
            if (true_negative + false_positive)
            else 0.0
        ),
        "report": binary_report,
        "confusion_matrix": binary_matrix.tolist(),
        "akiec_threshold": akiec_threshold,
        "mel_threshold": mel_threshold,
        "rule": "P(akiec) >= AKIEC threshold OR P(mel) >= MEL threshold",
        "positive_definition": "Malignant = AKIEC or MEL",
        "applied_to_checkpoint_type": bundle.kind,
    }

    return result


def evaluate_checkpoint_safe(*args, **kwargs) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return evaluate_checkpoint(*args, **kwargs), None
    except Exception as exc:
        return None, str(exc)


def predict_image(
    checkpoint_path: str | Path,
    image: Image.Image,
    akiec_threshold: float | None = None,
    mel_threshold: float | None = None,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> dict[str, Any]:
    """Run single-image inference and the research-only cancer threshold rule."""

    default_akiec, default_mel = thresholds_for_checkpoint(checkpoint_path)
    if akiec_threshold is None:
        akiec_threshold = default_akiec
    if mel_threshold is None:
        mel_threshold = default_mel

    bundle = load_checkpoint(checkpoint_path, image_size=image_size)
    rgb_image = image.convert("RGB")
    image_tensor = bundle.transform(rgb_image).unsqueeze(0).to(bundle.device)

    with torch.no_grad():
        logits = bundle.model(image_tensor)
        probabilities_tensor = F.softmax(logits, dim=1).squeeze(0).cpu()

    probability_map = {
        class_name: float(probabilities_tensor[index].item())
        for index, class_name in enumerate(bundle.class_names)
    }
    raw_predicted_index = int(torch.argmax(probabilities_tensor).item())
    raw_predicted_class = bundle.class_names[raw_predicted_index]
    threshold_decision = threshold_adjusted_prediction(
        probability_map,
        raw_predicted_class=raw_predicted_class,
        akiec_threshold=akiec_threshold,
        mel_threshold=mel_threshold,
    )
    final_predicted_class = threshold_decision["threshold_predicted_class"]

    return {
        "checkpoint_name": bundle.path.name,
        "checkpoint_type": bundle.kind,
        "architecture": "ResNet18",
        "device": str(bundle.device),
        "class_names": bundle.class_names,
        "raw_predicted_class": raw_predicted_class,
        "raw_predicted_probability": probability_map[raw_predicted_class],
        "threshold_predicted_class": final_predicted_class,
        "threshold_predicted_probability": probability_map[final_predicted_class],
        "prediction_overridden": threshold_decision["prediction_overridden"],
        # The public predicted_class fields now represent the final threshold-
        # adjusted seven-class result. Raw argmax remains available above.
        "predicted_class": final_predicted_class,
        "predicted_probability": probability_map[final_predicted_class],
        "probabilities": probability_map,
        "akiec_probability": threshold_decision["akiec_probability"],
        "mel_probability": threshold_decision["mel_probability"],
        "akiec_threshold": threshold_decision["akiec_threshold"],
        "mel_threshold": threshold_decision["mel_threshold"],
        "cancer_threshold_reached": threshold_decision["flagged"],
        "cancer_triggered_classes": threshold_decision["triggered_classes"],
        "cancer_rule": threshold_decision["rule"],
        "threshold_selection_rule": threshold_decision["selection_rule"],
        # Backward-compatible aliases for any existing callers.
        "mel_escalation": bool(
            threshold_decision["mel_probability"]
            >= threshold_decision["mel_threshold"]
        ),
        "original_binary_escalation": threshold_decision["flagged"],
        "original_akiec_threshold": threshold_decision["akiec_threshold"],
        "original_mel_threshold": threshold_decision["mel_threshold"],
    }


def predict_image_safe(*args, **kwargs) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return predict_image(*args, **kwargs), None
    except Exception as exc:
        return None, str(exc)


def checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Return display metadata without loading the full checkpoint."""

    path = Path(path)
    kind = checkpoint_kind_from_name(path)
    if kind == "federated":
        label = "Federated"
        notes = (
            "Uses the federated checkpoint branch: global_model_state_dict fallback, "
            "cnn. key mapping, and unweighted Focal Loss."
        )
    elif kind == "clinic":
        label = "Local"
        notes = (
            "Uses the clinic checkpoint branch: model_state_dict, saved class weights, "
            "and weighted Focal Loss."
        )
    elif kind == "centralized":
        label = "Centralized"
        notes = (
            "Uses the centralized checkpoint branch with weighted Focal Loss and the "
            "AKIEC/MEL binary threshold analysis."
        )
    else:
        label = "Checkpoint"
        notes = (
            "The filename does not identify a known branch. The checkpoint structure "
            "will be inspected when evaluation starts."
        )
    return {"path": path, "type": label, "kind": kind, "notes": notes}
