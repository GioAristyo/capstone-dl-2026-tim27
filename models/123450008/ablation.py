"""Ablation Sprint 2 (Status L3) — Jalur TL (123450008).

Menjalankan 3 ablation (1 seed) tanpa menyentuh data uji (--final / P05):
  1. Fitur: Energi saja (L0) vs ResNet-18 Log-Mel penuh (L1)
  2. Strategi TL: Pretrained freeze L1-L2 (T0) vs Scratch (T1) vs Linear Probe (T2)
  3. Split: Validasi acak P01-P04 (B0) vs Lintas partisipan P04 (B1)

Jalankan:
    $env:PYTHONHASHSEED="0"; python models/123450008/ablation.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def bangun_resnet(mode: str = "freeze_l12", num_classes: int = 3) -> nn.Module:
    if mode == "scratch":
        backbone = tv_models.resnet18(weights=None)
    else:
        try:
            backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        except Exception:
            backbone = tv_models.resnet18(weights=None)

    w_lama = backbone.conv1.weight.data
    conv1_baru = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    conv1_baru.weight.data = w_lama.mean(dim=1, keepdim=True)
    backbone.conv1 = conv1_baru

    if mode == "freeze_l12":
        for nama, p in backbone.named_parameters():
            if nama.startswith(("layer1", "layer2")):
                p.requires_grad = False
    elif mode == "linear_probe":
        for p in backbone.parameters():
            p.requires_grad = False

    in_f = backbone.fc.in_features
    backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_f, num_classes))
    return backbone


def latih_resnet(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
    mode: str = "freeze_l12", seed: int = 1, epochs: int = 10,
) -> tuple[float, float, float]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr_t = torch.tensor(np.asarray(Xtr, dtype=np.float32)).unsqueeze(1)
    ytr_t = torch.tensor(np.asarray(ytr, dtype=np.int64))
    Xva_t = torch.tensor(np.asarray(Xva, dtype=np.float32)).unsqueeze(1)

    model = bangun_resnet(mode=mode)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    n = len(Xtr_t)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 16):
            idx = perm[i : i + 16]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xva_t).argmax(1).numpy()

    f1 = macro_f1(yva, pred)
    acc = float((pred == yva).mean())
    return f1, acc, time.time() - t0


def latih_energi_saja(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, seed: int = 1
) -> tuple[float, float, float]:
    """L0: hanya rata-rata & std energi spektrogram (2 fitur) + linear classifier."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    def ekstrak(X: np.ndarray) -> torch.Tensor:
        mean = X.mean(axis=(1, 2))
        std = X.std(axis=(1, 2))
        return torch.tensor(np.stack([mean, std], axis=1), dtype=torch.float32)

    Ftr, Fva = ekstrak(Xtr), ekstrak(Xva)
    ytr_t = torch.tensor(np.asarray(ytr, dtype=np.int64))

    clf = nn.Linear(2, 3)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(100):
        opt.zero_grad()
        loss = loss_fn(clf(Ftr), ytr_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = clf(Fva).argmax(1).numpy()

    f1 = macro_f1(yva, pred)
    acc = float((pred == yva).mean())
    return f1, acc, time.time() - t0


def main() -> None:
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Xtr, ytr = np.asarray(Xtr), np.asarray(ytr)
    Xva, yva = np.asarray(Xva), np.asarray(yva)

    hasil: list[tuple[str, float, float, float]] = []

    # 1. L0 vs L1 (Energi saja vs ResNet-18 penuh)
    hasil.append(("L0: Energi saja (mean+std)", *latih_energi_saja(Xtr, ytr, Xva, yva)))
    f1_base, acc_base, dur_base = latih_resnet(Xtr, ytr, Xva, yva, mode="freeze_l12")
    hasil.append(("L1/T0/B1: ResNet-18 Pretrained (freeze L1-L2, lintas P04)", f1_base, acc_base, dur_base))

    # 2. T1 & T2 (Strategi TL)
    hasil.append(("T1: ResNet-18 Scratch (weights=None)", *latih_resnet(Xtr, ytr, Xva, yva, mode="scratch")))
    hasil.append(("T2: ResNet-18 Linear Probe (freeze semua backbone)", *latih_resnet(Xtr, ytr, Xva, yva, mode="linear_probe")))

    # 3. B0 (Validasi acak 80/20 dari gabungan P01-P04, tanpa P05)
    rng = np.random.default_rng(1)
    X_all = np.concatenate([Xtr, Xva], axis=0)
    y_all = np.concatenate([ytr, yva], axis=0)
    perm = rng.permutation(len(X_all))
    batas = int(0.8 * len(X_all))
    hasil.append((
        "B0: ResNet-18 Validasi Acak (80/20 P01-P04)",
        *latih_resnet(X_all[perm[:batas]], y_all[perm[:batas]], X_all[perm[batas:]], y_all[perm[batas:]], mode="freeze_l12"),
    ))

    print("\n| Varian Ablation | Macro-F1 | Akurasi | Durasi (s) |")
    print("|---|---:|---:|---:|")
    for nama, f1, acc, dur in hasil:
        print(f"| {nama} | {f1:.4f} | {acc:.4f} | {dur:.1f} |")


if __name__ == "__main__":
    main()