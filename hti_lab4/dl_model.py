"""Approach 2: a convolutional emotion classifier trained on FER-2013.

Default architecture is a compact VGG-style CNN trained from scratch, chosen so
the run needs no downloaded ImageNet weights and fits comfortably in a single
free-tier GPU session. `arch="resnet18"` switches to ImageNet transfer learning
for comparison.

Train: FER-2013 (28,709 train / 7,178 test images, 48x48 grayscale)
Test : CK+ (cross-dataset, never seen during training)
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .config import DLConfig, EMOTIONS, NUM_CLASSES
from .data import fer2013_index_remap, find_fer2013_splits


# --------------------------------------------------------------------------
# Architecture
# --------------------------------------------------------------------------
def build_model(cfg: DLConfig):
    """Construct the emotion CNN described by `cfg`."""
    import torch.nn as nn

    if cfg.arch == "resnet18":
        import torchvision

        model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        # Adapt the stem to single-channel input by averaging the RGB filters,
        # which preserves the pretrained response better than re-initialising.
        old = model.conv1
        new = nn.Conv2d(cfg.in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with_no_grad_copy(new, old, cfg.in_channels)
        model.conv1 = new
        model.fc = nn.Sequential(
            nn.Dropout(cfg.dropout), nn.Linear(model.fc.in_features, NUM_CLASSES)
        )
        return model

    return MiniVGG(cfg)


def with_no_grad_copy(new_conv, old_conv, in_channels: int) -> None:
    import torch

    with torch.no_grad():
        w = old_conv.weight.mean(dim=1, keepdim=True)
        new_conv.weight.copy_(w.repeat(1, in_channels, 1, 1))


class MiniVGG:
    """Factory shim so `build_model` can stay import-light."""

    def __new__(cls, cfg: DLConfig):
        import torch.nn as nn

        def block(cin: int, cout: int, drop: float) -> List:
            return [
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Dropout(drop),
            ]

        layers: List = []
        layers += block(cfg.in_channels, 64, 0.25)   # 48 -> 24
        layers += block(64, 128, 0.30)               # 24 -> 12
        layers += block(128, 256, 0.40)              # 12 -> 6
        layers += block(256, 512, 0.40)              # 6  -> 3
        layers += [
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(512, NUM_CLASSES),
        ]
        return nn.Sequential(*layers)


def architecture_rows(model, cfg: DLConfig) -> List[List[str]]:
    """(stage, detail) rows describing the network for the PDF."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if cfg.arch == "resnet18":
        stages = [
            ["Input", f"{cfg.in_channels}x{cfg.image_size}x{cfg.image_size} grayscale"],
            ["Backbone", "ResNet-18, ImageNet-pretrained, stem averaged to 1 channel"],
            ["Head", f"Dropout({cfg.dropout}) -> Linear(512, {NUM_CLASSES})"],
        ]
    else:
        stages = [
            ["Input", f"{cfg.in_channels}x{cfg.image_size}x{cfg.image_size} grayscale"],
            ["Block 1", "2x[Conv3x3(64) + BN + ReLU] -> MaxPool2 -> Dropout(0.25)"],
            ["Block 2", "2x[Conv3x3(128) + BN + ReLU] -> MaxPool2 -> Dropout(0.30)"],
            ["Block 3", "2x[Conv3x3(256) + BN + ReLU] -> MaxPool2 -> Dropout(0.40)"],
            ["Block 4", "2x[Conv3x3(512) + BN + ReLU] -> MaxPool2 -> Dropout(0.40)"],
            ["Head", f"GlobalAvgPool -> Linear(512) + BN + ReLU -> Dropout({cfg.dropout}) -> Linear({NUM_CLASSES})"],
        ]
    stages.append(["Parameters", f"{total:,} total / {trainable:,} trainable"])
    return stages


# --------------------------------------------------------------------------
# Data plumbing
# --------------------------------------------------------------------------
def build_transforms(cfg: DLConfig, train: bool):
    from torchvision import transforms

    base = [transforms.Grayscale(num_output_channels=cfg.in_channels)]
    if train:
        base += [
            transforms.RandomHorizontalFlip(p=cfg.aug_hflip_p),
            transforms.RandomAffine(
                degrees=cfg.aug_rotation_deg,
                translate=(cfg.aug_translate, cfg.aug_translate),
                scale=tuple(cfg.aug_scale),
            ),
        ]
    base += [
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([cfg.norm_mean] * cfg.in_channels, [cfg.norm_std] * cfg.in_channels),
    ]
    return transforms.Compose(base)


def build_fer_loaders(cfg: DLConfig, fer_root: str, num_workers: int = 2):
    """DataLoaders over FER-2013, with labels remapped to `config.EMOTIONS`."""
    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    splits = find_fer2013_splits(fer_root)
    remap = fer2013_index_remap()

    def target_transform(y: int) -> int:
        return int(remap[y])

    train_ds = ImageFolder(
        splits["train"], transform=build_transforms(cfg, True), target_transform=target_transform
    )
    val_dir = splits.get("test") or splits["train"]
    val_ds = ImageFolder(
        val_dir, transform=build_transforms(cfg, False), target_transform=target_transform
    )

    train_ld = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=True,
    )
    val_ld = DataLoader(
        val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )
    return train_ld, val_ld, train_ds, splits


def class_weights_from_folder(train_ds) -> np.ndarray:
    """Inverse-frequency weights over `config.EMOTIONS`, mean-normalised."""
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for _, y in train_ds.samples:
        counts[int(train_ds.target_transform(y))] += 1
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (NUM_CLASSES * counts)
    return w / w.mean()


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
@dataclass
class TrainingHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    lr: List[float] = field(default_factory=list)
    epochs_run: int = 0
    best_val_acc: float = 0.0
    seconds: float = 0.0
    device: str = "cpu"
    n_train: int = 0
    n_val: int = 0


def set_seed(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(
    cfg: DLConfig,
    fer_root: str,
    checkpoint_path: str | None = None,
    num_workers: int = 2,
    verbose: bool = True,
) -> Tuple[object, TrainingHistory]:
    """Train the CNN on FER-2013 and return the best-validation checkpoint."""
    import torch
    import torch.nn as nn

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ld, val_ld, train_ds, _ = build_fer_loaders(cfg, fer_root, num_workers)
    model = build_model(cfg).to(device)

    weight = None
    if cfg.class_weighting:
        weight = torch.tensor(
            class_weights_from_folder(train_ds), dtype=torch.float32, device=device
        )
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.lr_factor, patience=cfg.lr_patience
    )

    history = TrainingHistory(
        device=str(device), n_train=len(train_ld.dataset), n_val=len(val_ld.dataset)
    )
    best_state = None
    best_acc = -1.0
    stale = 0
    started = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run_loss = run_correct = run_total = 0
        for x, y in train_ld:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * y.size(0)
            run_correct += (out.argmax(1) == y).sum().item()
            run_total += y.size(0)

        tr_loss = run_loss / max(run_total, 1)
        tr_acc = run_correct / max(run_total, 1)
        va_loss, va_acc = evaluate_loader(model, val_ld, criterion, device)

        scheduler.step(va_acc)
        history.train_loss.append(tr_loss)
        history.train_acc.append(tr_acc)
        history.val_loss.append(va_loss)
        history.val_acc.append(va_acc)
        history.lr.append(optimizer.param_groups[0]["lr"])
        history.epochs_run = epoch

        if verbose:
            print(
                f"epoch {epoch:3d}/{cfg.epochs}  "
                f"train {tr_loss:.4f}/{tr_acc:.4f}  val {va_loss:.4f}/{va_acc:.4f}  "
                f"lr {optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )

        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
            if checkpoint_path:
                os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
                torch.save(best_state, checkpoint_path)
        else:
            stale += 1
            if stale >= cfg.early_stopping_patience:
                if verbose:
                    print(f"early stop at epoch {epoch} (no val gain for {stale})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history.best_val_acc = max(best_acc, 0.0)
    history.seconds = time.time() - started
    return model, history


def evaluate_loader(model, loader, criterion, device) -> Tuple[float, float]:
    import torch

    model.eval()
    loss_sum = correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


# --------------------------------------------------------------------------
# Inference on CK+
# --------------------------------------------------------------------------
def predict_images(model, images: np.ndarray, cfg: DLConfig, batch_size: int = 128):
    """Run the trained CNN over raw CK+ frames.

    CK+ frames arrive as uint8 [n, 48, 48]; the same normalisation used at
    training time is applied, and nothing else - no test-time augmentation, so
    the comparison against FACS stays like-for-like.

    Returns:
        (predicted emotion names, softmax probability matrix [n, 7]).
    """
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    model.eval()

    x = torch.from_numpy(np.asarray(images, dtype=np.float32) / 255.0).unsqueeze(1)
    if cfg.in_channels > 1:
        x = x.repeat(1, cfg.in_channels, 1, 1)
    if x.shape[-1] != cfg.image_size:
        x = F.interpolate(
            x, size=(cfg.image_size, cfg.image_size), mode="bilinear", align_corners=False
        )
    x = (x - cfg.norm_mean) / cfg.norm_std

    probs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            batch = x[i : i + batch_size].to(device)
            probs.append(F.softmax(model(batch), dim=1).cpu().numpy())

    prob = np.concatenate(probs, axis=0) if probs else np.zeros((0, NUM_CLASSES))
    preds = [EMOTIONS[i] for i in prob.argmax(axis=1)]
    return preds, prob
