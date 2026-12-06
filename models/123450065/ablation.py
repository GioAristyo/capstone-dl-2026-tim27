"""Eksperimen ablation Sprint 2 untuk jalur Transformer (123450065).

Menjalankan tiga ablation yang disarankan pembimbing pada Status L3 tanpa menyentuh
data uji (P05 / --final) dan tanpa mengubah ``src/common/`` maupun ``src/protokol/``:
  1. ``agc``   : Bukti AGC — fitur level dBFS saja (L0) vs MFCC / Log-mel (L1) + tabel dBFS 1/2/3 m.
  2. ``ruang`` : Fitur standar (F0) vs fitur ruang/gema tanpa petunjuk level global (F1).
  3. ``blok``  : Validasi acak per ucapan (B0) vs lintas blok/penutur (B1) + kontrol label acak.

Cara pakai (dari akar repo, setelah ``source .venv/bin/activate``):
    PYTHONHASHSEED=0 python models/123450065/ablation.py --seed 1
    PYTHONHASHSEED=0 python models/123450065/ablation.py --ablation agc --seed 1
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as T
from scipy.fft import dct
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run import AudioTransformer  # noqa: E402
from src.common import evaluate, manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

SR = 16000


def set_seed(seed: int) -> None:
    """Tetapkan seed NumPy dan PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def muat_kondisi_latih_val() -> list[dict]:
    """Muat metadata & jendela audio 1.0-2.0 s untuk P01-P04 saja (P05 tidak disentuh)."""
    label_path = data.DATA_DIR / "label.csv"
    if not label_path.exists():
        data.muat()

    abaikan_path = data.DATA_DIR / "kondisi_dikeluarkan.txt"
    dikeluarkan: set[int] = set()
    if abaikan_path.exists():
        for baris in abaikan_path.read_text("utf-8").splitlines():
            teks = baris.strip()
            if teks and not teks.startswith("#") and teks.isdigit():
                dikeluarkan.add(int(teks))

    mel_tf = T.MelSpectrogram(sample_rate=SR, n_fft=512, win_length=512, hop_length=160, n_mels=64)
    diizinkan = set(data.PARTISIPAN_LATIH) | set(data.PARTISIPAN_VAL)
    sampel: list[dict] = []

    with label_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            part = row["partisipan"].strip()
            if part not in diizinkan:
                continue  # Pastikan P05 (data uji) tidak pernah dimuat di sini
            cid = int(row["kondisi"])
            if cid in dikeluarkan:
                continue

            rel = row.get("berkas_audio") or f"audio/kondisi_{cid:03d}.wav"
            audio_path = data.DATA_DIR / rel
            if not audio_path.exists():
                audio_path = data.DATA_DIR / "audio" / Path(rel).name

            wav_1s = data.potong_jendela_ucapan(audio_path)
            with torch.no_grad():
                mel = mel_tf(torch.from_numpy(wav_1s).unsqueeze(0))
                log_mel = torch.log(mel + 1e-6).squeeze(0).numpy().astype(np.float32)

            rms = float(np.sqrt(np.mean(wav_1s ** 2)))
            peak = float(np.max(np.abs(wav_1s)))
            sampel.append({
                "kondisi": cid,
                "blok": int(row["blok"]),
                "partisipan": part,
                "jarak_str": row["jarak"].strip(),
                "y": int(data.MAP_LABEL[row["jarak"].strip()]),
                "wav": wav_1s,
                "log_mel": log_mel,
                "rms_db": float(20.0 * np.log10(rms + 1e-10)),
                "peak_db": float(20.0 * np.log10(peak + 1e-10)),
                "frac_zero": float((wav_1s == 0.0).mean()),
            })
    return sampel


def standarisasi_latih_val(X_tr: np.ndarray, X_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standarisasi global memakai mean & std dari data latih saja."""
    mu = float(X_tr.mean())
    sigma = float(X_tr.std()) + 1e-6
    return ((X_tr - mu) / sigma).astype(np.float32), ((X_va - mu) / sigma).astype(np.float32)


def latih_dan_nilai_trf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
    epochs: int = 15,
    batch_size: int = 16,
    standarisasi: bool = True,
) -> dict[str, float]:
    """Latih AudioTransformer dan kembalikan metrik validasi resmi."""
    set_seed(seed)
    if standarisasi:
        X_tr, X_va = standarisasi_latih_val(X_tr, X_va)

    Xtr_t = torch.tensor(np.asarray(X_tr, dtype=np.float32))
    ytr_t = torch.tensor(np.asarray(y_tr, dtype=np.int64))
    Xva_t = torch.tensor(np.asarray(X_va, dtype=np.float32))

    model = AudioTransformer(n_mels=Xtr_t.shape[1], seq_len=Xtr_t.shape[2], num_classes=3)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    n = len(Xtr_t)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(Xva_t).argmax(1).numpy()
    return evaluate.metrik_klasifikasi(np.asarray(y_va), pred)


def nilai_klasik(clf, F_tr: np.ndarray, y_tr: np.ndarray, F_va: np.ndarray, y_va: np.ndarray) -> dict[str, float]:
    """Standarisasi fitur tabular dari latih saja, latih pengklasifikasi, lalu ukur metrik."""
    scaler = StandardScaler()
    F_tr_s = scaler.fit_transform(F_tr)
    F_va_s = scaler.transform(F_va)
    clf.fit(F_tr_s, y_tr)
    pred = clf.predict(F_va_s)
    return evaluate.metrik_klasifikasi(np.asarray(y_va), pred)


def ekstrak_mfcc_stat(X_logmel: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
    """Ringkas MFCC (mean & std sepanjang waktu) -> vektor (N, 26)."""
    mfcc = dct(X_logmel, type=2, axis=1, norm="ortho")[:, :n_mfcc, :]
    return np.hstack([mfcc.mean(axis=2), mfcc.std(axis=2)]).astype(np.float32)


def ekstrak_fitur_ruang_per_frame(wav_1s: np.ndarray, log_mel: np.ndarray) -> np.ndarray:
    """Ekstrak ciri ruang/gema per frame (6, 101) sebagai proksi DRR dan rasio energi awal/akhir.

    Saluran yang dihitung:
      0) rasio energi awal vs akhir 50 ms relatif terhadap puncak ucapan (global, diulang per frame)
      1) rasio modulasi temporal envelope (energi cepat vs lambat — gema meredam modulasi cepat)
      2) kemiringan peluruhan envelope setelah puncak ucapan (dB/detik, proksi waktu dengung)
      3) rasio energi pita tinggi (>2 kHz) vs pita vokal tengah (300-2000 Hz) per frame
      4) kerataan spektrum (spectral flatness) per frame
      5) beda energi antar-frame berurutan (fluks energi envelope)
    """
    n_frame = log_mel.shape[1]
    hop = 160
    win = 512

    # Energi jangka pendek per 10 ms (101 frame) dengan padding agar panjang sama
    pad = np.pad(wav_1s, (win // 2, win // 2))
    energi_frame = np.array(
        [np.mean(pad[i * hop : i * hop + win] ** 2) + 1e-12 for i in range(n_frame)],
        dtype=np.float32,
    )
    idx_puncak = int(np.argmax(energi_frame))

    # 0. Rasio energi awal (50 ms = 5 frame sejak puncak) vs ekor (>50 ms setelah puncak)
    awal = energi_frame[idx_puncak : min(n_frame, idx_puncak + 5)].sum()
    akhir = energi_frame[min(n_frame, idx_puncak + 5) :].sum() + 1e-12
    rasio_awal_akhir_db = float(10.0 * np.log10((awal + 1e-12) / akhir))

    # 1. Rasio modulasi envelope (variasi cepat vs rata-rata energi)
    env_db = 10.0 * np.log10(energi_frame)
    diff_env = np.diff(env_db, prepend=env_db[0])
    mod_rasio = float(np.std(diff_env) / (np.std(env_db) + 1e-6))

    # 2. Kemiringan peluruhan dari puncak hingga akhir jendela (proksi RT60/DRR)
    ekor = env_db[idx_puncak:]
    if len(ekor) >= 3:
        t_ekor = np.arange(len(ekor), dtype=np.float32) * 0.01
        slope = float(np.polyfit(t_ekor, ekor, 1)[0])
    else:
        slope = 0.0

    # 3. Rasio pita tinggi vs tengah dari log-mel (pita ~0-64 terurut rendah -> tinggi)
    # 64 pita mel di 0-8 kHz: pita ~12-40 sekitar 300-2500 Hz, pita >40 sekitar >2.5 kHz
    rendah_tengah = log_mel[10:40, :].mean(axis=0)
    tinggi = log_mel[40:, :].mean(axis=0)
    rasio_hl = (tinggi - rendah_tengah).astype(np.float32)

    # 4. Spectral flatness per frame pada domain energi mel
    mel_lin = np.exp(log_mel)
    geo_mean = np.exp(np.mean(log_mel, axis=0))
    ari_mean = np.mean(mel_lin, axis=0) + 1e-12
    flatness = (geo_mean / ari_mean).astype(np.float32)

    # 5. Fluks envelope per frame
    fluks = diff_env.astype(np.float32)

    saluran = np.vstack([
        np.full(n_frame, rasio_awal_akhir_db, dtype=np.float32),
        np.full(n_frame, mod_rasio, dtype=np.float32),
        np.full(n_frame, slope, dtype=np.float32),
        rasio_hl,
        flatness,
        fluks,
    ])
    return saluran


def cetak_tabel(judul: str, baris: list[tuple[str, dict[str, float], str]]) -> None:
    """Cetak hasil ablation dalam format tabel Markdown."""
    print(f"\n### {judul}")
    print("| Varian | val_acc | val_macro_f1 | Keterangan |")
    print("|---|---|---|---|")
    for nama, mt, ket in baris:
        print(f"| {nama} | {mt['acc']:.4f} | {mt['macro_f1']:.4f} | {ket} |")


def jalankan_ablation_agc(sampel: list[dict], seed: int) -> None:
    """Ablation 1: Bukti AGC — tabel dBFS per jarak dan komparasi L0 (dBFS) vs L1."""
    print("\n### Tabel dBFS per Jarak (Latih P01-P03 & Validasi P04; P05 tidak disentuh)")
    print("| Kelompok | Jarak | n | RMS dBFS (rerata ± sb) | Puncak dBFS (rerata ± sb) | Fraksi nol rerata |")
    print("|---|---|---|---|---|---|")
    tr_s = [s for s in sampel if s["partisipan"] in data.PARTISIPAN_LATIH]
    va_s = [s for s in sampel if s["partisipan"] in data.PARTISIPAN_VAL]
    for label_kel, grup in [("Latih (P01-P03)", tr_s), ("Validasi (P04)", va_s), ("Non-hening (<50% nol)", [s for s in sampel if s["frac_zero"] < 0.5])]:
        for j_str in ("1 m", "2 m", "3 m"):
            sub = [s for s in grup if s["jarak_str"] == j_str]
            rms_arr = np.array([s["rms_db"] for s in sub], dtype=np.float32)
            pk_arr = np.array([s["peak_db"] for s in sub], dtype=np.float32)
            zf_arr = np.array([s["frac_zero"] for s in sub], dtype=np.float32)
            print(
                f"| {label_kel} | {j_str} | {len(sub)} | "
                f"{rms_arr.mean():.2f} ± {rms_arr.std():.2f} | "
                f"{pk_arr.mean():.2f} ± {pk_arr.std():.2f} | {zf_arr.mean():.2%} |"
            )

    F_tr_lvl = np.array([[s["rms_db"], s["peak_db"]] for s in tr_s], dtype=np.float32)
    F_va_lvl = np.array([[s["rms_db"], s["peak_db"]] for s in va_s], dtype=np.float32)
    y_tr = np.array([s["y"] for s in tr_s], dtype=np.int64)
    y_va = np.array([s["y"] for s in va_s], dtype=np.int64)

    X_tr_mel = np.stack([s["log_mel"] for s in tr_s])
    X_va_mel = np.stack([s["log_mel"] for s in va_s])

    hasil = [
        ("L0_dbfs_logreg", nilai_klasik(LogisticRegression(max_iter=500, random_state=seed), F_tr_lvl, y_tr, F_va_lvl, y_va), "Hanya RMS + puncak dBFS (linear)"),
        ("L0_dbfs_rf", nilai_klasik(RandomForestClassifier(n_estimators=200, max_depth=4, random_state=seed), F_tr_lvl, y_tr, F_va_lvl, y_va), "Hanya RMS + puncak dBFS (RF)"),
        ("L1_mfcc_logreg", nilai_klasik(LogisticRegression(max_iter=500, random_state=seed), ekstrak_mfcc_stat(X_tr_mel), y_tr, ekstrak_mfcc_stat(X_va_mel), y_va), "MFCC mean+std tanpa fitur ruang"),
        ("L1_trf_logmel", latih_dan_nilai_trf(X_tr_mel, y_tr, X_va_mel, y_va, seed=seed), "Transformer Log-mel 64x101 (Sprint 1)"),
    ]
    cetak_tabel("Ablation 1 — Bukti AGC (Level dBFS vs MFCC / Log-mel)", hasil)


def jalankan_ablation_ruang(sampel: list[dict], seed: int) -> None:
    """Ablation 2: Fitur standar vs fitur ruang/gema (menghilangkan petunjuk level global)."""
    tr_s = [s for s in sampel if s["partisipan"] in data.PARTISIPAN_LATIH]
    va_s = [s for s in sampel if s["partisipan"] in data.PARTISIPAN_VAL]
    y_tr = np.array([s["y"] for s in tr_s], dtype=np.int64)
    y_va = np.array([s["y"] for s in va_s], dtype=np.int64)

    X_tr_mel = np.stack([s["log_mel"] for s in tr_s])
    X_va_mel = np.stack([s["log_mel"] for s in va_s])

    # CMVN per ucapan (hapus rata-rata level global per contoh)
    X_tr_cmvn = X_tr_mel - X_tr_mel.mean(axis=(1, 2), keepdims=True)
    X_va_cmvn = X_va_mel - X_va_mel.mean(axis=(1, 2), keepdims=True)

    # Fitur ruang (6 saluran x 101 frame) distandarisasi dari latih saja
    R_tr = np.stack([ekstrak_fitur_ruang_per_frame(s["wav"], s["log_mel"]) for s in tr_s])
    R_va = np.stack([ekstrak_fitur_ruang_per_frame(s["wav"], s["log_mel"]) for s in va_s])
    mu_r = R_tr.mean(axis=(0, 2), keepdims=True)
    sd_r = R_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    R_tr_s = ((R_tr - mu_r) / sd_r).astype(np.float32)
    R_va_s = ((R_va - mu_r) / sd_r).astype(np.float32)

    X_tr_mel_s, X_va_mel_s = standarisasi_latih_val(X_tr_mel, X_va_mel)
    X_tr_cmvn_s, X_va_cmvn_s = standarisasi_latih_val(X_tr_cmvn, X_va_cmvn)

    X_tr_plus = np.concatenate([X_tr_cmvn_s, R_tr_s], axis=1)
    X_va_plus = np.concatenate([X_va_cmvn_s, R_va_s], axis=1)

    hasil = [
        ("F0_trf_logmel", latih_dan_nilai_trf(X_tr_mel_s, y_tr, X_va_mel_s, y_va, seed=seed, standarisasi=False), "Log-mel standar (baseline Transformer)"),
        ("F0_trf_cmvn", latih_dan_nilai_trf(X_tr_cmvn_s, y_tr, X_va_cmvn_s, y_va, seed=seed, standarisasi=False), "Log-mel tanpa level global (CMVN)"),
        ("F1_trf_ruang_saja", latih_dan_nilai_trf(R_tr_s, y_tr, R_va_s, y_va, seed=seed, standarisasi=False), "Hanya 6 fitur ruang/gema (6x101)"),
        ("F1_trf_cmvn_ruang", latih_dan_nilai_trf(X_tr_plus, y_tr, X_va_plus, y_va, seed=seed, standarisasi=False), "Log-mel CMVN + 6 fitur ruang (70x101)"),
    ]
    cetak_tabel("Ablation 2 — Fitur Standar vs Fitur Ruang (Tanpa Level)", hasil)


def jalankan_ablation_blok(sampel: list[dict], seed: int) -> None:
    """Ablation 3: Validasi acak per ucapan (B0) vs lintas blok/penutur (B1) + kontrol label acak."""
    X_all = np.stack([s["log_mel"] for s in sampel])
    y_all = np.array([s["y"] for s in sampel], dtype=np.int64)
    part_all = np.array([s["partisipan"] for s in sampel])
    blok_all = np.array([s["blok"] for s in sampel])

    # B0: acak terstratifikasi per ucapan (135 latih / 45 val dari P01-P04)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=45, random_state=seed)
    idx_tr_b0, idx_va_b0 = next(sss.split(X_all, y_all))
    mt_b0 = latih_dan_nilai_trf(X_all[idx_tr_b0], y_all[idx_tr_b0], X_all[idx_va_b0], y_all[idx_va_b0], seed=seed)

    # B1_blok: tahan 3 blok penuh di P01-P04 (1 blok per jarak: blok 1=3m, blok 2=1m, blok 3=2m -> 45 val)
    # Pilih satu blok per kelas jarak agar seimbang 15/15/15 tanpa kebocoran blok
    blok_per_kelas = {}
    for b in np.unique(blok_all):
        ys = y_all[blok_all == b]
        if len(np.unique(ys)) == 1:
            blok_per_kelas.setdefault(int(ys[0]), []).append(int(b))
    rng = np.random.RandomState(seed)
    blok_val = [int(rng.choice(blok_per_kelas[k])) for k in sorted(blok_per_kelas)]
    mask_va_blok = np.isin(blok_all, blok_val)
    if mask_va_blok.sum() == 45:
        mt_b1_blok = latih_dan_nilai_trf(X_all[~mask_va_blok], y_all[~mask_va_blok], X_all[mask_va_blok], y_all[mask_va_blok], seed=seed)
        ket_blok = f"Lintas blok penuh (blok val={blok_val})"
    else:
        mt_b1_blok = {"acc": float("nan"), "macro_f1": float("nan")}
        ket_blok = "Struktur blok tidak seragam"

    # B1_penutur: protokol resmi (latih P01-P03, validasi P04)
    mask_tr = np.isin(part_all, data.PARTISIPAN_LATIH)
    mask_va = np.isin(part_all, data.PARTISIPAN_VAL)
    mt_b1_penutur = latih_dan_nilai_trf(X_all[mask_tr], y_all[mask_tr], X_all[mask_va], y_all[mask_va], seed=seed)

    # Kontrol label acak pada split resmi
    y_tr_acak = y_all[mask_tr].copy()
    np.random.RandomState(seed + 100).shuffle(y_tr_acak)
    mt_acak = latih_dan_nilai_trf(X_all[mask_tr], y_tr_acak, X_all[mask_va], y_all[mask_va], seed=seed)

    hasil = [
        ("B0_acak_ucapan", mt_b0, "Acak per ucapan di P01-P04 (menipu, bocor blok/penutur)"),
        ("B1_lintas_blok", mt_b1_blok, ket_blok),
        ("B1_lintas_penutur", mt_b1_penutur, "Protokol resmi: P01-P03 latih, P04 val"),
        ("Kontrol_label_acak", mt_acak, "Split resmi dengan y_train diacak"),
    ]
    cetak_tabel("Ablation 3 — Validasi Acak vs Lintas Blok/Penutur", hasil)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ablation", choices=["all", "agc", "ruang", "blok"], default="all")
    a = ap.parse_args()

    dh = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    print(f"Transformer (123450065) Ablation Sprint 2 | seed={a.seed} | data_hash={dh}")

    sampel = muat_kondisi_latih_val()
    print(f"Jumlah kondisi dimuat (P01-P04, tanpa P05): {len(sampel)}")

    if a.ablation in ("all", "agc"):
        jalankan_ablation_agc(sampel, a.seed)
    if a.ablation in ("all", "ruang"):
        jalankan_ablation_ruang(sampel, a.seed)
    if a.ablation in ("all", "blok"):
        jalankan_ablation_blok(sampel, a.seed)


if __name__ == "__main__":
    main()
