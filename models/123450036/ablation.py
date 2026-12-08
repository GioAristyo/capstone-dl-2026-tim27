from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

# Muat SpektrogramCNN dari run.py menggunakan importlib karena nama folder diawali angka
spec = importlib.util.spec_from_file_location("run_cnn", Path(__file__).resolve().parent / "run.py")
run_cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cnn)
SpektrogramCNN = run_cnn.SpektrogramCNN


def ekstrak_fitur_level(X: np.ndarray) -> np.ndarray:
    """L0: Rata-rata dan simpangan baku energi/level per ucapan."""
    mean_lvl = X.mean(axis=(1, 2), keepdims=True)
    std_lvl = X.std(axis=(1, 2), keepdims=True)
    return np.concatenate([mean_lvl.squeeze(-1), std_lvl.squeeze(-1)], axis=1)


def ekstrak_fitur_ruang(X: np.ndarray) -> np.ndarray:
    """F1: Fitur ruang (rasio energi awal/akhir waktu & rasio frekuensi rendah/tinggi)."""
    batas_waktu = max(1, int(X.shape[2] * 0.3))
    energi_awal = np.exp(X[:, :, :batas_waktu]).mean(axis=(1, 2))
    energi_akhir = np.exp(X[:, :, batas_waktu:]).mean(axis=(1, 2)) + 1e-8
    rasio_drr = np.log(energi_awal / energi_akhir)[:, None]

    batas_frek = X.shape[1] // 2
    energi_rendah = X[:, :batas_frek, :].mean(axis=(1, 2))[:, None]
    energi_tinggi = X[:, batas_frek:, :].mean(axis=(1, 2))[:, None]
    selisih_spektral = energi_rendah - energi_tinggi

    return np.hstack([rasio_drr, energi_rendah, energi_tinggi, selisih_spektral])


def tambah_kanal_ruang(X: np.ndarray) -> np.ndarray:
    """Menyisipkan peta fitur ruang ke input spektrogram untuk CNN F1."""
    fitur_r = ekstrak_fitur_ruang(X)
    peta_ruang = np.tile(fitur_r[:, 0:1, None], (1, X.shape[1], X.shape[2]))
    return X + 0.1 * peta_ruang


def latih_cnn_varian(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int = 1) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32).unsqueeze(1)
    ytr_t = torch.tensor(ytr, dtype=torch.int64)
    Xva_t = torch.tensor(Xva, dtype=torch.float32).unsqueeze(1)

    model = SpektrogramCNN(num_classes=3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    n = len(Xtr_t)
    model.train()
    for _ in range(15):
        perm = torch.randperm(n)
        for i in range(0, n, 16):
            idx = perm[i : i + 16]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        return model(Xva_t).argmax(1).numpy()


def main() -> None:
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Xtr = np.asarray(Xtr, dtype=np.float32)
    ytr = np.asarray(ytr, dtype=np.int64)
    Xva = np.asarray(Xva, dtype=np.float32)
    yva = np.asarray(yva, dtype=np.int64)

    print("=== 1. TABEL DISTRIBUSI LEVEL ENERGI (PROKSI dBFS) PER JARAK ===")
    X_all = np.concatenate([Xtr, Xva], axis=0)
    y_all = np.concatenate([ytr, yva], axis=0)
    for k, label_jarak in enumerate(["1 m", "2 m", "3 m"]):
        subset = X_all[y_all == k]
        print(f"Jarak {label_jarak} (n={len(subset)}): rerata={subset.mean():.2f}, sd={subset.std():.2f}")

    print("\n=== 2. ABLATION JALUR CNN (1 SEED) ===")
    clf_l0 = RandomForestClassifier(n_estimators=50, random_state=1)
    clf_l0.fit(ekstrak_fitur_level(Xtr), ytr)
    pred_l0 = clf_l0.predict(ekstrak_fitur_level(Xva))
    f1_l0 = f1_score(yva, pred_l0, average="macro", zero_division=0)
    galat_l0 = np.abs(pred_l0 - yva).mean()

    pred_l1 = latih_cnn_varian(Xtr, ytr, Xva, seed=1)
    f1_l1 = f1_score(yva, pred_l1, average="macro", zero_division=0)
    galat_l1 = np.abs(pred_l1 - yva).mean()

    pred_f1 = latih_cnn_varian(tambah_kanal_ruang(Xtr), ytr, tambah_kanal_ruang(Xva), seed=1)
    f1_f1 = f1_score(yva, pred_f1, average="macro", zero_division=0)
    galat_f1 = np.abs(pred_f1 - yva).mean()

    print(f"L0 (Hanya Level)            -> F1-makro: {f1_l0:.4f} | Galat rata-rata: {galat_l0:.4f} m")
    print(f"L1 / F0 (Spektrogram Penuh) -> F1-makro: {f1_l1:.4f} | Galat rata-rata: {galat_l1:.4f} m")
    print(f"F1 (Spektrogram + Ruang)    -> F1-makro: {f1_f1:.4f} | Galat rata-rata: {galat_f1:.4f} m")

    print("\n=== 3. ABLATION PEMBANDING NON-DL (1 SEED) ===")
    Xtr_stat = np.hstack([Xtr.mean(axis=2), Xtr.std(axis=2)])
    Xva_stat = np.hstack([Xva.mean(axis=2), Xva.std(axis=2)])

    rf_base0 = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=1)
    rf_base0.fit(Xtr_stat, ytr)
    pred_b0 = rf_base0.predict(Xva_stat)
    f1_b0 = f1_score(yva, pred_b0, average="macro", zero_division=0)
    galat_b0 = np.abs(pred_b0 - yva).mean()

    Xtr_b1 = np.hstack([Xtr_stat, ekstrak_fitur_ruang(Xtr)])
    Xva_b1 = np.hstack([Xva_stat, ekstrak_fitur_ruang(Xva)])
    rf_base1 = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=1)
    rf_base1.fit(Xtr_b1, ytr)
    pred_b1 = rf_base1.predict(Xva_b1)
    f1_b1 = f1_score(yva, pred_b1, average="macro", zero_division=0)
    galat_b1 = np.abs(pred_b1 - yva).mean()

    print(f"Base-0 (Statistik Spektral)         -> F1-makro: {f1_b0:.4f} | Galat rata-rata: {galat_b0:.4f} m")
    print(f"Base-1 (+ Fitur Ruang DRR/Energi)   -> F1-makro: {f1_b1:.4f} | Galat rata-rata: {galat_b1:.4f} m")

    print("\n=== 4. KONFIGURASI AKHIR NON-DL (3 SEED -> results/baseline/metrics.json) ===")
    out_base = AKAR / "results" / "baseline"
    out_base.mkdir(parents=True, exist_ok=True)
    for s in [1, 2, 3]:
        t0 = time.time()
        rf_final = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=s)
        rf_final.fit(Xtr_b1, ytr)
        pred_s = rf_final.predict(Xva_b1).astype(np.int64)
        durasi = time.time() - t0
        np.save(out_base / "pred_val.npy", pred_s)
        subprocess.run([
            sys.executable, "-m", "src.common.evaluate",
            "--nim", "baseline", "--model", "non_dl_ruang",
            "--seed", str(s), "--pred-val", str(out_base / "pred_val.npy"),
            "--durasi", f"{durasi:.1f}", "--perangkat", "cpu laptop"
        ], check=True, cwd=AKAR)


if __name__ == "__main__":
    main()