"""
Train a compact, high-accuracy PyTorch CNN for printed & drawn math symbol recognition.
Uses aspect-ratio-preserving 28x28 glyph crops across diverse Windows fonts + stroke augmentations.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "math_cnn.pt"

CLASSES: list[str] = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
    "k", "l", "m", "n", "o", "p", "q", "r", "s", "t",
    "u", "v", "w", "x", "y", "z",
    "+", "-", "*", "/", "=", "(", ")", "[", "]", "^",
    ".", ",", "<", ">", "!", "%", "√", "π", "×", "÷",
]


class MathSymbolCNN(nn.Module):
    def __init__(self, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 160),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(160, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def normalize_glyph(gray_crop: np.ndarray, size: int = 28) -> np.ndarray:
    """Center a white-on-black (or dark-on-light inverted) glyph into a square 28x28 float32 array [0, 1]."""
    if gray_crop.size == 0:
        return np.zeros((size, size), dtype=np.float32)

    h, w = gray_crop.shape[:2]
    # Keep aspect ratio inside (size - 6) x (size - 6)
    inner = size - 6
    scale = min(inner / max(w, 1), inner / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray_crop, (nw, nh), interpolation=interp)

    canvas = np.zeros((size, size), dtype=np.uint8)
    x0 = (size - nw) // 2
    y0 = (size - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas.astype(np.float32) / 255.0


def _load_fonts() -> list[ImageFont.FreeTypeFont]:
    font_dir = Path(r"C:\Windows\Fonts")
    candidates = [
        "arial.ttf", "arialbd.ttf", "ariali.ttf",
        "times.ttf", "timesbd.ttf", "timesi.ttf",
        "calibri.ttf", "calibrib.ttf", "calibrii.ttf",
        "consola.ttf", "consolab.ttf",
        "cour.ttf", "courbd.ttf",
        "georgia.ttf", "georgiab.ttf", "georgiai.ttf",
        "segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf",
        "verdana.ttf", "verdanab.ttf",
        "tahoma.ttf", "tahomabd.ttf",
        "comic.ttf", "comicbd.ttf",
        "trebuc.ttf", "cambria.ttc", "seguisym.ttf",
    ]
    loaded: list[ImageFont.FreeTypeFont] = []
    for fname in candidates:
        fpath = font_dir / fname
        if fpath.exists():
            for sz in (36, 48, 60):
                try:
                    loaded.append(ImageFont.truetype(str(fpath), sz))
                except Exception:
                    pass
    if not loaded:
        loaded.append(ImageFont.load_default())
    return loaded


def _render_char(ch: str, font: ImageFont.FreeTypeFont) -> np.ndarray | None:
    img = Image.new("L", (140, 140), 0)
    draw = ImageDraw.Draw(img)
    try:
        bbox = draw.textbbox((70, 70), ch, font=font, anchor="mm")
    except Exception:
        draw.text((35, 35), ch, fill=255, font=font)
        arr = np.array(img)
        ys, xs = np.where(arr > 25)
        if len(xs) == 0:
            return None
        return arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    draw.text((70, 70), ch, fill=255, font=font, anchor="mm")
    arr = np.array(img)
    ys, xs = np.where(arr > 25)
    if len(xs) == 0 or len(ys) == 0:
        return None
    # Reject fallback tofu box (check if char not in font for special unicode)
    crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return crop


def _augment_glyph(crop: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = crop.shape
    pad = max(6, max(h, w) // 3)
    padded = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ph, pw = padded.shape

    # Random rotation & slight shear
    angle = rng.uniform(-11.0, 11.0)
    shear = rng.uniform(-0.12, 0.12)
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle, rng.uniform(0.9, 1.1))
    M[0, 1] += shear
    warped = cv2.warpAffine(padded, M, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0)

    # Random dilation / erosion to simulate thin pen vs bold font
    op = rng.random()
    if op < 0.25:
        k = np.ones((2, 2), np.uint8)
        warped = cv2.dilate(warped, k, iterations=1)
    elif op < 0.45 and min(h, w) > 6:
        k = np.ones((2, 2), np.uint8)
        warped = cv2.erode(warped, k, iterations=1)

    if rng.random() < 0.3:
        warped = cv2.GaussianBlur(warped, (3, 3), rng.uniform(0.3, 0.8))

    ys, xs = np.where(warped > 25)
    if len(xs) > 0 and len(ys) > 0:
        warped = warped[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return normalize_glyph(warped, 28)


def build_dataset(samples_per_class: int = 280) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(42)
    fonts = _load_fonts()
    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for cls_idx, ch in enumerate(CLASSES):
        base_crops: list[np.ndarray] = []
        for font in fonts:
            crop = _render_char(ch, font)
            if crop is not None and crop.shape[0] >= 2 and crop.shape[1] >= 2:
                # For unicode symbols, skip fonts that render a hollow tofu rectangle
                if ch in {"√", "π", "×", "÷"}:
                    border_ratio = (
                        np.mean(crop[0, :] > 128)
                        + np.mean(crop[-1, :] > 128)
                        + np.mean(crop[:, 0] > 128)
                        + np.mean(crop[:, -1] > 128)
                    ) / 4.0
                    center_empty = np.mean(crop[crop.shape[0] // 4 : -crop.shape[0] // 4 or None, crop.shape[1] // 4 : -crop.shape[1] // 4 or None] > 128)
                    if border_ratio > 0.75 and center_empty < 0.1:
                        continue
                base_crops.append(crop)

        if not base_crops:
            raise RuntimeError(f"No font rendered glyph '{ch}'")

        # Add clean unaugmented samples + augmented samples
        for i in range(samples_per_class):
            src = base_crops[i % len(base_crops)]
            if i < len(base_crops):
                X_list.append(normalize_glyph(src, 28))
            else:
                X_list.append(_augment_glyph(src, rng))
            y_list.append(cls_idx)

    X = np.stack(X_list, axis=0)[:, None, :, :]  # (N, 1, 28, 28)
    y = np.array(y_list, dtype=np.int64)
    return X, y


def train_and_save() -> float:
    torch.manual_seed(42)
    X, y = build_dataset(samples_per_class=240)
    idx = np.random.default_rng(42).permutation(len(X))
    X, y = X[idx], y[idx]

    split = int(0.9 * len(X))
    X_train, y_train = torch.from_numpy(X[:split]), torch.from_numpy(y[:split])
    X_val, y_val = torch.from_numpy(X[split:]), torch.from_numpy(y[split:])

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True)
    model = MathSymbolCNN(len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(10):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_val).argmax(dim=1)
        acc = float((preds == y_val).float().mean().item())

    torch.save({"state_dict": model.state_dict(), "classes": CLASSES}, MODEL_PATH)
    print(f"Saved {MODEL_PATH} | Val Accuracy: {acc * 100:.2f}% | Classes: {len(CLASSES)}")
    return acc


if __name__ == "__main__":
    train_and_save()
