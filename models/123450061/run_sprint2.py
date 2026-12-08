"""Eksperimen ablation Sprint 2 untuk jalur Autoencoder (123450061)."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T

from scipy.fft import dct
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import evaluate, manifest, split
from src.protokol import data


NIM = "123450061"
SR = 16000


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def muat_latih_val_saja():
    """Memuat data P01-P04 saja, tanpa memuat audio P05."""

    label_path = data.DATA_DIR / "label.csv"

    if not label_path.exists():
        raise FileNotFoundError(
            "File data/label.csv tidak ditemukan."
        )

    abaikan_path = data.DATA_DIR / "kondisi_dikeluarkan.txt"
    dikeluarkan = set()

    if abaikan_path.exists():
        for line in abaikan_path.read_text("utf-8").splitlines():
            line = line.strip()

            if line and not line.startswith("#") and line.isdigit():
                dikeluarkan.add(int(line))

    mel_tf = T.MelSpectrogram(
        sample_rate=SR,
        n_fft=512,
        win_length=512,
        hop_length=160,
        n_mels=64
    )

    peserta_diizinkan = (
        set(data.PARTISIPAN_LATIH)
        | set(data.PARTISIPAN_VAL)
    )

    sampel = []

    with label_path.open("r", encoding="utf-8") as f:

        for row in csv.DictReader(f):

            part = row["partisipan"].strip()

            if part not in peserta_diizinkan:
                continue

            cid = int(row["kondisi"])

            if cid in dikeluarkan:
                continue

            rel = (
                row.get("berkas_audio")
                or f"audio/kondisi_{cid:03d}.wav"
            )

            audio_path = data.DATA_DIR / rel

            if not audio_path.exists():
                audio_path = (
                    data.DATA_DIR
                    / "audio"
                    / Path(rel).name
                )

            wav_1s = data.potong_jendela_ucapan(audio_path)

            with torch.no_grad():

                mel = mel_tf(
                    torch.from_numpy(wav_1s).unsqueeze(0)
                )

                log_mel = (
                    torch.log(mel + 1e-6)
                    .squeeze(0)
                    .numpy()
                    .astype(np.float32)
                )

            rms = float(
                np.sqrt(np.mean(wav_1s ** 2))
            )

            peak = float(
                np.max(np.abs(wav_1s))
            )

            sampel.append({
                "kondisi": cid,
                "partisipan": part,
                "jarak": row["jarak"].strip(),
                "y": int(
                    data.MAP_LABEL[row["jarak"].strip()]
                ),
                "wav": wav_1s.astype(np.float32),
                "log_mel": log_mel,
                "rms_db": float(
                    20.0 * np.log10(rms + 1e-10)
                ),
                "peak_db": float(
                    20.0 * np.log10(peak + 1e-10)
                ),
            })

    if not sampel:
        raise RuntimeError(
            "Tidak ada sampel P01-P04 yang berhasil dimuat."
        )

    parts = {
        s["partisipan"] for s in sampel
    }

    assert parts.issubset(peserta_diizinkan)
    assert "P05" not in parts

    return sampel


def pisah_resmi(sampel):

    tr = [
        s for s in sampel
        if s["partisipan"] in data.PARTISIPAN_LATIH
    ]

    va = [
        s for s in sampel
        if s["partisipan"] in data.PARTISIPAN_VAL
    ]

    if not tr or not va:
        raise RuntimeError(
            "Data latih atau validasi kosong."
        )

    return tr, va


def fitur_mfcc_stat(logmel, n_mfcc=13):
    """Ekstraksi MFCC-like menggunakan DCT-II dari log-mel."""

    mfcc = dct(
        logmel,
        type=2,
        axis=0,
        norm="ortho"
    )[:n_mfcc, :]

    fitur = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1)
    ])

    return fitur.astype(np.float32)

def fitur_ruang_stat(wav_1s, logmel):
    """Ekstraksi enam proksi fitur ruang dan gema."""

    n_frame = logmel.shape[1]
    hop = 160
    win = 512

    pad = np.pad(
        wav_1s,
        (win // 2, win // 2)
    )

    energi = np.array([
        np.mean(
            pad[i * hop:i * hop + win] ** 2
        ) + 1e-12
        for i in range(n_frame)
    ], dtype=np.float32)

    idx_peak = int(np.argmax(energi))

    awal = energi[
        idx_peak:min(n_frame, idx_peak + 5)
    ].sum()

    akhir = energi[
        min(n_frame, idx_peak + 5):
    ].sum() + 1e-12

    rasio_awal_akhir = float(
        10.0 * np.log10(
            (awal + 1e-12) / akhir
        )
    )

    env_db = 10.0 * np.log10(energi)

    diff_env = np.diff(
        env_db,
        prepend=env_db[0]
    )

    modulasi = float(
        np.std(diff_env) /
        (np.std(env_db) + 1e-6)
    )

    ekor = env_db[idx_peak:]

    if len(ekor) >= 3:
        t = np.arange(
            len(ekor),
            dtype=np.float32
        ) * 0.01

        slope = float(
            np.polyfit(t, ekor, 1)[0]
        )
    else:
        slope = 0.0

    rendah_tengah = logmel[10:40, :].mean(axis=0)
    tinggi = logmel[40:, :].mean(axis=0)

    rasio_hl = tinggi - rendah_tengah

    mel_lin = np.exp(
        np.clip(logmel, -50, 50)
    )

    geo = np.exp(
        np.mean(logmel, axis=0)
    )

    ari = np.mean(
        mel_lin,
        axis=0
    ) + 1e-12

    flatness = geo / ari

    fluks = diff_env

    channels = np.vstack([
        np.full(n_frame, rasio_awal_akhir),
        np.full(n_frame, modulasi),
        np.full(n_frame, slope),
        rasio_hl,
        flatness,
        fluks
    ])

    fitur = np.concatenate([
        channels.mean(axis=1),
        channels.std(axis=1)
    ])

    return fitur.astype(np.float32)


def standardisasi_train(Xtr, Xva):
    """Standardisasi hanya berdasarkan data latih."""

    scaler = StandardScaler()

    Xtr_std = scaler.fit_transform(Xtr)
    Xva_std = scaler.transform(Xva)

    return (
        Xtr_std.astype(np.float32),
        Xva_std.astype(np.float32)
    )

def latih_ae(Xtr, ytr, Xva, yva, seed, nama):
    """Melatih Autoencoder dan classifier pada fitur hasil ekstraksi."""

    set_seed(seed)

    device = torch.device("cpu")

    Xtr_std, Xva_std = standardisasi_train(Xtr, Xva)

    x_train = torch.tensor(
        Xtr_std,
        dtype=torch.float32,
        device=device
    )

    x_val = torch.tensor(
        Xva_std,
        dtype=torch.float32,
        device=device
    )

    y_train = torch.tensor(
        ytr,
        dtype=torch.long,
        device=device
    )

    y_val = torch.tensor(
        yva,
        dtype=torch.long,
        device=device
    )

    input_dim = x_train.shape[1]

    latent_dim = 32 if input_dim < 100 else 128

    class Autoencoder(nn.Module):

        def __init__(self):
            super().__init__()

            hidden = max(64, min(512, input_dim))

            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, latent_dim)
            )

            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, input_dim)
            )

        def forward(self, x):
            return self.decoder(self.encoder(x))

        def encode(self, x):
            return self.encoder(x)

    model = Autoencoder().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5
    )

    loss_fn = nn.MSELoss()

    generator = torch.Generator().manual_seed(seed)

    loader = DataLoader(
        TensorDataset(x_train),
        batch_size=16,
        shuffle=True,
        generator=generator
    )

    best_loss = float("inf")
    best_state = None
    patience = 0

    for epoch in range(100):

        model.train()

        for (batch,) in loader:

            optimizer.zero_grad()

            output = model(batch)

            loss = loss_fn(output, batch)

            loss.backward()

            optimizer.step()

        model.eval()

        with torch.no_grad():
            val_loss = loss_fn(
                model(x_val),
                x_val
            ).item()

        if val_loss < best_loss:

            best_loss = val_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

            patience = 0

        else:
            patience += 1

        if patience >= 15:
            break

    if best_state is None:
        raise RuntimeError(
            f"Pelatihan AE {nama} gagal."
        )

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        ztr = model.encode(x_train)
        zva = model.encode(x_val)

    clf = nn.Linear(latent_dim, 3).to(device)

    opt_clf = torch.optim.Adam(
        clf.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    clf_loss = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_clf = None
    patience_clf = 0

    for epoch in range(200):

        clf.train()

        opt_clf.zero_grad()

        loss = clf_loss(
            clf(ztr),
            y_train
        )

        loss.backward()
        opt_clf.step()

        clf.eval()

        with torch.no_grad():

            pred = clf(zva).argmax(dim=1)

            acc = (
                pred == y_val
            ).float().mean().item()

        if acc > best_acc:

            best_acc = acc

            best_clf = copy.deepcopy(
                clf.state_dict()
            )

            patience_clf = 0

        else:
            patience_clf += 1

        if patience_clf >= 20:
            break

    if best_clf is None:
        raise RuntimeError(
            f"Pelatihan classifier {nama} gagal."
        )

    clf.load_state_dict(best_clf)
    clf.eval()

    with torch.no_grad():
        pred = clf(zva).argmax(dim=1)

    return pred.cpu().numpy().astype(np.int64)


def nilai_l0_dbfs(tr, va, seed):

    Ftr = np.array([
        [s["rms_db"], s["peak_db"]]
        for s in tr
    ], dtype=np.float32)

    Fva = np.array([
        [s["rms_db"], s["peak_db"]]
        for s in va
    ], dtype=np.float32)

    ytr = np.array([
        s["y"] for s in tr
    ], dtype=np.int64)

    scaler = StandardScaler()

    Ftr = scaler.fit_transform(Ftr)
    Fva = scaler.transform(Fva)

    clf = LogisticRegression(
        max_iter=500,
        random_state=seed
    )

    clf.fit(Ftr, ytr)

    return clf.predict(Fva).astype(np.int64)

def simpan_hasil(nama, pred, yval, seed, durasi, keterangan):

    out = (
        AKAR
        / "results"
        / NIM
        / "sprint2"
        / nama
    )

    out.mkdir(parents=True, exist_ok=True)

    pred_path = out / "pred_val.npy"

    np.save(
        pred_path,
        np.asarray(pred, dtype=np.int64)
    )

    metrik_asli = evaluate.metrik_klasifikasi(
        np.asarray(yval),
        np.asarray(pred)
    )

    metrik = {
        f"val_{k}": round(float(v), 6)
        for k, v in metrik_asli.items()
    }

    hasil = {
        "varian": nama,
        "metrik": metrik,
        "seed": int(seed),
        "data_hash": manifest.data_hash(
            f"split:{split.SEED_SPLIT}".encode()
        ),
        "perangkat": "cpu laptop",
        "model": "ae",
        "n_val": int(len(yval)),
        "n_test": 0,
        "durasi_detik": round(float(durasi), 3)
    }

    (out / "metrics.json").write_text(
        json.dumps(
            hasil,
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    print(
        f"{nama}: {metrik} | durasi={durasi:.2f}s"
    )

    return hasil


def jalankan_agc(tr, va, seed):

    ytr = np.array([
        s["y"] for s in tr
    ], dtype=np.int64)

    yva = np.array([
        s["y"] for s in va
    ], dtype=np.int64)

    t0 = time.time()

    pred_l0 = nilai_l0_dbfs(
        tr, va, seed
    )

    hasil_l0 = simpan_hasil(
        "agc_L0_dbfs",
        pred_l0,
        yva,
        seed,
        time.time() - t0,
        "RMS dan peak dBFS dengan Logistic Regression."
    )

    Xtr = np.stack([
        fitur_mfcc_stat(s["log_mel"])
        for s in tr
    ])

    Xva = np.stack([
        fitur_mfcc_stat(s["log_mel"])
        for s in va
    ])

    t0 = time.time()

    pred_l1 = latih_ae(
        Xtr, ytr, Xva, yva,
        seed, "agc_L1_mfcc_AE"
    )

    hasil_l1 = simpan_hasil(
        "agc_L1_mfcc_AE",
        pred_l1,
        yva,
        seed,
        time.time() - t0,
        "AE menggunakan MFCC mean dan std."
    )

    return [hasil_l0, hasil_l1]


def jalankan_ruang(tr, va, seed):

    ytr = np.array([
        s["y"] for s in tr
    ], dtype=np.int64)

    yva = np.array([
        s["y"] for s in va
    ], dtype=np.int64)

    Xtr_f0 = np.stack([
        fitur_mfcc_stat(s["log_mel"])
        for s in tr
    ])

    Xva_f0 = np.stack([
        fitur_mfcc_stat(s["log_mel"])
        for s in va
    ])

    Xtr_f1 = np.stack([
        np.concatenate([
            fitur_mfcc_stat(s["log_mel"]),
            fitur_ruang_stat(s["wav"], s["log_mel"])
        ])
        for s in tr
    ])

    Xva_f1 = np.stack([
        np.concatenate([
            fitur_mfcc_stat(s["log_mel"]),
            fitur_ruang_stat(s["wav"], s["log_mel"])
        ])
        for s in va
    ])

    t0 = time.time()

    pred_f0 = latih_ae(
        Xtr_f0, ytr, Xva_f0, yva,
        seed, "ruang_F0_AE"
    )

    hasil_f0 = simpan_hasil(
        "ruang_F0_AE",
        pred_f0,
        yva,
        seed,
        time.time() - t0,
        "AE menggunakan MFCC mean dan std."
    )

    t0 = time.time()

    pred_f1 = latih_ae(
        Xtr_f1, ytr, Xva_f1, yva,
        seed, "ruang_F1_AE"
    )

    hasil_f1 = simpan_hasil(
        "ruang_F1_AE",
        pred_f1,
        yva,
        seed,
        time.time() - t0,
        "AE menggunakan MFCC dan proksi fitur ruang."
    )

    return [hasil_f0, hasil_f1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=1
    )

    parser.add_argument(
        "--ablation",
        choices=["all", "agc", "ruang"],
        default="all"
    )

    args = parser.parse_args()

    set_seed(args.seed)

    print(
        f"AE Sprint 2 | seed={args.seed}"
    )

    sampel = muat_latih_val_saja()

    tr, va = pisah_resmi(sampel)

    print(
        f"Data latih: {len(tr)}"
    )

    print(
        f"Data validasi: {len(va)}"
    )

    print(
        "P05 tidak dimuat oleh loader eksperimen."
    )

    semua_hasil = []

    if args.ablation in ("all", "agc"):

        semua_hasil.extend(
            jalankan_agc(tr, va, args.seed)
        )

    if args.ablation in ("all", "ruang"):

        semua_hasil.extend(
            jalankan_ruang(tr, va, args.seed)
        )

    print("\nRINGKASAN HASIL")

    print(
        "| Varian | Accuracy | Macro F1 |"
    )

    print("|---|---:|---:|")

    for h in semua_hasil:

        m = h["metrik"]


        print(
            f"| {h['varian']} "
            f"| {m['val_acc']:.4f} "
            f"| {m['val_macro_f1']:.4f} |"
        )

if __name__ == "__main__":
    main()