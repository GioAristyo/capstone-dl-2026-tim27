"""Pemotong data primer meja Tim 27 -> format yang dibaca src/protokol/data.py.

Dipanggil otomatis oleh ``data.muat()`` bila ``data/label.csv`` belum ada dan arsip meja sudah
diekstrak ke ``data/mentah/``. Bisa juga dijalankan manual:

    python -m src.protokol.pemotong_primer                 # bawaan: --mode asli (Sprint 1)
    python -m src.protokol.pemotong_primer --mode geser    # untuk eksperimen Sprint 2

Masukan (ekstrak arsip pengelola meja):
    data/mentah/sesi/label.csv              label sesi (no, jarak, partisipan, t_mulai_host, ...)
    data/mentah/web/audio_index.csv         berkas, t_mulai_host, sample_rate, jumlah_sampel
    data/mentah/web/audio/audio-XXXX.wav    potongan 60 s, mono int16, 48 kHz

Keluaran (format sama dengan data simulasi):
    data/label.csv                          kondisi,blok,partisipan,jarak,kata,ulangan,t_mulai,t_selesai,berkas_audio,geser_detik
    data/audio/kondisi_XXX.wav              2.5 s per kondisi, mono int16, 16 kHz
    data/ringkasan_pemotongan.csv           cakupan audio & RMS tiap kondisi (bahan CATATAN-SESI.md)

Waktu: t_mulai_host potongan audio web dan label.csv sesi sama-sama memakai jam komputer meja, jadi
sampel_awal = round((t_mulai_kondisi - t_mulai_potongan) * sample_rate). Celah antar-potongan
(~0.1-0.3 s) diisi nol dan dicatat sebagai cakupan < 1.

Mode pemotongan:
    asli   : [t_mulai, t_mulai + 2.5 s) apa adanya. Dipakai di Sprint 1 (arahan pembimbing, 28 Nov).
    geser  : [t_mulai + GESER, ...) dengan GESER tetap (bawaan 0.7 s). Pada data 18 Nov ucapan rata-rata
             muncul ~2.2 s setelah t_mulai, sehingga jendela protokol 1.0-2.0 s banyak meleset.
    pusat  : puncak energi pita suara (300-3400 Hz, rerata 0.3 s) di [t_mulai, t_mulai + 3.0 s), dicari
             dari audio saja (tanpa label), diletakkan di detik 1.5.
Nilai geser ditulis di kolom geser_detik label.csv, sehingga ikut masuk data_hash.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav
from scipy.signal import butter, resample_poly, sosfiltfilt

AKAR = Path(__file__).resolve().parents[2]
DATA = AKAR / "data"
MENTAH = DATA / "mentah"
SR_ASAL, SR_TUJUAN = 48000, 16000
DURASI = 2.5  # detik per kondisi (rencana: durasi_kondisi_detik)
_SOS_SUARA = butter(4, [300, 3400], btype="band", fs=SR_ASAL, output="sos")


def ada_data_mentah() -> bool:
    return (MENTAH / "sesi" / "label.csv").exists() and (MENTAH / "web" / "audio_index.csv").exists()


def muat_potongan() -> list[tuple[float, np.ndarray]]:
    potongan = []
    with (MENTAH / "web" / "audio_index.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sr, x = wav.read(MENTAH / "web" / "audio" / r["berkas"])
            assert sr == SR_ASAL == int(r["sample_rate"]), f"{r['berkas']}: laju {sr}"
            potongan.append((float(r["t_mulai_host"]), x.astype(np.float32) / 32768.0))
    return sorted(potongan, key=lambda p: p[0])


def ambil_segmen(potongan, t0: float, durasi: float) -> tuple[np.ndarray, float]:
    """Gabungkan sampel dari semua potongan yang beririsan dengan [t0, t0+durasi)."""
    n = int(round(durasi * SR_ASAL))
    keluar = np.zeros(n, np.float32)
    terisi = np.zeros(n, bool)
    for t_pot, x in potongan:
        awal = int(round((t0 - t_pot) * SR_ASAL))  # indeks di potongan untuk sampel keluaran ke-0
        a, b = max(0, awal), min(len(x), awal + n)
        if a < b:
            keluar[a - awal:b - awal] = x[a:b]
            terisi[a - awal:b - awal] = True
    return keluar, float(terisi.mean())


def cari_puncak_ucapan(potongan, t0: float, cari_detik: float = 3.0) -> float:
    """Waktu (detik meja) pusat 0.3 s terkeras pada pita suara di [t0, t0 + cari_detik)."""
    seg, _ = ambil_segmen(potongan, t0, cari_detik)
    y = sosfiltfilt(_SOS_SUARA, seg)
    h = SR_ASAL // 100  # 10 ms
    e = (y[: len(y) // h * h].reshape(-1, h) ** 2).mean(1)
    e = np.convolve(e, np.ones(30) / 30, mode="same")
    return t0 + float(np.argmax(e)) * 0.01


def siapkan(mode: str = "asli", geser: float = 0.7) -> None:
    if mode not in ("asli", "geser", "pusat"):
        raise ValueError(f"mode tidak dikenal: {mode}")
    potongan = muat_potongan()
    (DATA / "audio").mkdir(parents=True, exist_ok=True)
    with (MENTAH / "sesi" / "label.csv").open(encoding="utf-8") as f:
        label = list(csv.DictReader(f))

    baris_label, baris_ringkas = [], []
    for r in label:
        k = int(r["no"])
        t0 = float(r["t_mulai_host"])
        if mode == "geser":
            t_potong = t0 + geser
        elif mode == "pusat":
            t_potong = cari_puncak_ucapan(potongan, t0) - 1.5
        else:
            t_potong = t0
        seg48, cakupan = ambil_segmen(potongan, t_potong, DURASI)
        seg16 = resample_poly(seg48, 1, 3).astype(np.float32)
        rel = f"audio/kondisi_{k:03d}.wav"
        wav.write(DATA / rel, SR_TUJUAN, (np.clip(seg16, -1, 1) * 32767).astype(np.int16))

        ucapan = seg16[int(1.0 * SR_TUJUAN):int(2.0 * SR_TUJUAN)]  # jendela protokol 1.0-2.0 s
        rms_db = 20 * np.log10(np.sqrt(np.mean(ucapan ** 2)) + 1e-10)
        baris_label.append({"kondisi": k, "blok": r["blok"], "partisipan": r["partisipan"],
                            "jarak": r["jarak"], "kata": r["kata"], "ulangan": r["ulangan"],
                            "t_mulai": r["t_mulai_host"], "t_selesai": r["t_selesai_host"],
                            "berkas_audio": rel, "geser_detik": f"{t_potong - t0:.2f}"})
        baris_ringkas.append({"kondisi": k, "partisipan": r["partisipan"], "jarak": r["jarak"],
                              "kata": r["kata"], "geser_detik": f"{t_potong - t0:.2f}",
                              "cakupan_audio": f"{cakupan:.4f}", "rms_db_jendela": f"{rms_db:.2f}"})

    # ringkasan ditulis lebih dulu; label.csv terakhir, karena keberadaannya menandai "data siap"
    for nama, isi in (("ringkasan_pemotongan.csv", baris_ringkas), ("label.csv", baris_label)):
        with (DATA / nama).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(isi[0]))
            w.writeheader()
            w.writerows(isi)

    kurang = [b for b in baris_ringkas if float(b["cakupan_audio"]) < 1.0]
    print(f"[pemotong_primer] mode={mode}: {len(baris_label)} kondisi -> data/label.csv, data/audio/; "
          f"{len(kurang)} kondisi cakupan audio < 100% (celah antar-potongan)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["asli", "geser", "pusat"], default="asli")
    ap.add_argument("--geser", type=float, default=0.7, help="detik, untuk --mode geser")
    a = ap.parse_args()
    siapkan(a.mode, a.geser)


if __name__ == "__main__":
    main()
