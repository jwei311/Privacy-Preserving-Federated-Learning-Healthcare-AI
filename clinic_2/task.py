"""Shared lightweight model definition for the federated-learning demo."""

from collections import OrderedDict
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

NUM_CLASSES = 7


class Net(nn.Module):
    """Small CNN designed for quick CPU-based live demonstrations."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(48, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_parameters(model: nn.Module) -> list[np.ndarray]:
    """Convert a PyTorch state dictionary to Flower NumPy parameters."""
    return [value.detach().cpu().numpy() for value in model.state_dict().values()]


def set_parameters(model: nn.Module, parameters: Iterable[np.ndarray]) -> None:
    """Load Flower NumPy parameters into a PyTorch model."""
    state_dict = OrderedDict(
        (key, torch.as_tensor(value))
        for key, value in zip(model.state_dict().keys(), parameters)
    )
    model.load_state_dict(state_dict, strict=True)

# Client-side data and training utilities
import os
from pathlib import Path

import pandas as pd
from PIL import Image
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import transforms

LABEL_MAP = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6,
}

APP_DIR = Path(__file__).resolve().parent

# Portable clinic-local paths. In Docker, mount the host dataset to these paths
# (or override them with CLINIC_DATA_DIR / CLINIC_METADATA_PATH).
DEFAULT_METADATA_PATH = Path(
    os.getenv("CLINIC_METADATA_PATH", str(APP_DIR / "metadata.csv"))
).expanduser().resolve()
DEFAULT_DATA_DIR = Path(
    os.getenv("CLINIC_DATA_DIR", str(APP_DIR / "data"))
).expanduser().resolve()

# Live-demo defaults, all overrideable without editing source code.
IMAGE_SIZE = max(16, int(os.getenv("FL_DEMO_IMAGE_SIZE", "64")))
BATCH_SIZE = max(1, int(os.getenv("FL_DEMO_BATCH_SIZE", "16")))
MAX_SAMPLES = max(2, int(os.getenv("FL_DEMO_MAX_SAMPLES", "300")))
VALIDATION_RATIO = float(os.getenv("FL_VALIDATION_RATIO", "0.20"))
LOCAL_EPOCHS = max(1, int(os.getenv("FL_LOCAL_EPOCHS", "1")))
LEARNING_RATE = float(os.getenv("FL_LEARNING_RATE", "0.001"))
FEDPROX_MU = float(os.getenv("FL_FEDPROX_MU", "0.01"))
RANDOM_SEED = int(os.getenv("FL_RANDOM_SEED", "42"))
NUM_WORKERS = max(0, int(os.getenv("FL_NUM_WORKERS", "0")))

if not 0.0 < VALIDATION_RATIO < 1.0:
    raise ValueError("FL_VALIDATION_RATIO must be between 0 and 1.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HAM10000Dataset(Dataset):
    """Loads HAM10000-style metadata from data/metadata.csv."""

    def __init__(self, csv_file: str | Path, image_dir: str | Path, transform=None) -> None:
        self.df = pd.read_csv(csv_file).reset_index(drop=True)
        required = {"image_id", "dx"}
        missing = required.difference(self.df.columns)
        if missing:
            raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")

        unknown = sorted(set(self.df["dx"].astype(str)) - set(LABEL_MAP))
        if unknown:
            raise ValueError(f"Unknown labels in metadata.csv: {unknown}")

        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[int(index)]
        image_name = str(row["image_id"])
        if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
            image_name += ".jpg"

        image_path = self.image_dir / image_name
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, LABEL_MAP[str(row["dx"])]


def _class_weights(dataset: HAM10000Dataset, selected_indices: list[int]) -> torch.Tensor:
    """Compute mild inverse-frequency weights from this clinic's demo subset."""
    labels = dataset.df.iloc[selected_indices]["dx"].map(LABEL_MAP)
    counts = labels.value_counts().to_dict()
    total = max(1, len(selected_indices))
    weights = [total / max(1, counts.get(class_id, 0)) for class_id in range(NUM_CLASSES)]
    weights = torch.tensor(weights, dtype=torch.float32)
    return weights / weights.mean()


def load_data(
    metadata_path: str | Path | None = None,
    image_dir: str | Path | None = None,
):
    """Create deterministic loaders from configurable clinic-local paths."""
    csv_file = Path(metadata_path or DEFAULT_METADATA_PATH).expanduser().resolve()
    image_dir = Path(image_dir or DEFAULT_DATA_DIR).expanduser().resolve()

    if not csv_file.exists():
        raise FileNotFoundError(f"Missing metadata file: {csv_file}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image folder: {image_dir}")

    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ToTensor(),
        ]
    )
    eval_transform = transforms.Compose(
        [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor()]
    )

    # Two dataset objects keep augmentation out of validation while sharing metadata.
    train_source = HAM10000Dataset(csv_file, image_dir, train_transform)
    eval_source = HAM10000Dataset(csv_file, image_dir, eval_transform)

    sample_count = min(MAX_SAMPLES, len(train_source))
    if sample_count < 2:
        raise ValueError("Each clinic needs at least two valid metadata rows.")

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    chosen = torch.randperm(len(train_source), generator=generator)[:sample_count].tolist()

    val_count = max(1, int(sample_count * VALIDATION_RATIO))
    train_count = sample_count - val_count
    if train_count < 1:
        train_count, val_count = 1, sample_count - 1

    split_generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_positions, val_positions = random_split(
        range(sample_count), [train_count, val_count], generator=split_generator
    )
    train_indices = [chosen[i] for i in train_positions.indices]
    val_indices = [chosen[i] for i in val_positions.indices]

    train_dataset = Subset(train_source, train_indices)
    val_dataset = Subset(eval_source, val_indices)
    weights = _class_weights(train_source, train_indices)

    trainloader = DataLoader(
        train_dataset,
        batch_size=min(BATCH_SIZE, len(train_dataset)),
        shuffle=True,
        num_workers=NUM_WORKERS,
    )
    valloader = DataLoader(
        val_dataset,
        batch_size=min(BATCH_SIZE, len(val_dataset)),
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    print(
        f"Loaded {sample_count} demo samples: "
        f"{len(train_dataset)} train / {len(val_dataset)} validation"
    )
    return trainloader, valloader, weights


class FocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 1.5) -> None:
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(outputs, targets, weight=self.weight, reduction="none")
        probability = torch.exp(-ce)
        return (((1.0 - probability) ** self.gamma) * ce).mean()


def train(
    model: nn.Module,
    trainloader: DataLoader,
    global_parameters: list[torch.Tensor],
    class_weights: torch.Tensor,
    epochs: int = LOCAL_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    mu: float = FEDPROX_MU,
) -> float:
    """Train locally using a correctly scaled FedProx objective."""
    model.to(DEVICE)
    model.train()
    criterion = FocalLoss(weight=class_weights.to(DEVICE), gamma=1.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    global_parameters = [parameter.to(DEVICE) for parameter in global_parameters]

    total_loss = 0.0
    batch_count = 0
    for _ in range(epochs):
        for images, labels in trainloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            base_loss = criterion(outputs, labels)
            proximal_term = sum(
                torch.sum((local - global_value) ** 2)
                for local, global_value in zip(model.parameters(), global_parameters)
            )
            loss = base_loss + (mu / 2.0) * proximal_term
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            batch_count += 1

    return total_loss / max(1, batch_count)


def test(model: nn.Module, dataloader: DataLoader) -> tuple[float, float]:
    model.to(DEVICE)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    sample_count = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(images)
            total_loss += float(criterion(outputs, labels).cpu())
            predictions = outputs.argmax(dim=1)
            correct += int((predictions == labels).sum().cpu())
            sample_count += labels.numel()

    return total_loss / max(1, len(dataloader)), correct / max(1, sample_count)