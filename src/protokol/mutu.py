"""Diagnostik mutu data primer Tim 27 (Sprint 2 — Status L3).

Jalankan:
    python -m src.protokol.mutu
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav

from src.protokol.data import DATA_DIR, potong_jendela_ucapan


def hitung_rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-10))


def posisi_puncak_detik(audio_path: Path) -> float:
    sr, x = wav.read(str(audio_path))
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
    win = max(1, int(0.1 * sr))  # jendela 100 ms
    energi = np.convolve(x ** 2, np.ones(win) / win, mode="same")
    return float(np.argmax(energi) / sr)


def main() -> None:
    label_path = DATA_DIR / "label.csv"
    if not label_path.exists():
        raise FileNotFoundError(f"{label_path} tidak ditemukan. Jalankan data.muat() dulu.")

    rows = list(csv.DictReader(label_path.open(encoding="utf-8")))
    print(f"=== DIAGNOSTIK MUTU DATA TIM 27 ({len(rows)} kondisi) ===\n")

    db_per_jarak: dict[str, list[float]] = defaultdict(list)
    nol_per_part_jarak: dict[tuple[str, str], list[float]] = defaultdict(list)
    puncak_list: list[float] = []
    blok_jarak: dict[str, Counter] = defaultdict(Counter)
    hilang = 0

    for r in rows:
        k = int(r["kondisi"])
        jarak = r["jarak"].strip()
        part = r["partisipan"].strip()
        blok = r.get("blok", "-").strip()
        rel = r.get("berkas_audio") or f"audio/kondisi_{k:03d}.wav"
        apath = DATA_DIR / rel
        if not apath.exists():
            hilang += 1
            continue

        jendela = potong_jendela_ucapan(apath)  # 1.0 - 2.0 s
        db = hitung_rms_db(jendela)
        rasio_nol = float(np.mean(np.abs(jendela) < 1e-4))

        db_per_jarak[jarak].append(db)
        nol_per_part_jarak[(part, jarak)].append(rasio_nol)
        puncak_list.append(posisi_puncak_detik(apath))
        blok_jarak[blok][jarak] += 1

    # 1. Mutu dBFS vs Jarak (Indikasi AGC)
    print("1. Kekerasan Suara (dBFS) pada Jendela 1.0-2.0 s per Jarak:")
    for j in sorted(db_per_jarak):
        vals = np.array(db_per_jarak[j])
        lemah = float(np.mean(vals < -55.0) * 100)
        print(f"   - {j}: rerata = {vals.mean():.2f} dB (sd = {vals.std():.2f}), lemah(<-55dB) = {lemah:.1f}%")

    # 2. Rasio Sampel Nol / Hening per Partisipan & Jarak
    print("\n2. Rerata Rasio Sampel Hening/Nol (|x| < 1e-4) pada Jendela 1.0-2.0 s:")
    for (p, j), vals in sorted(nol_per_part_jarak.items()):
        print(f"   - {p} | {j}: {np.mean(vals) * 100:.1f}%")

    # 3. Posisi Puncak Ucapan (Uji Geser Jendela)
    puncak_arr = np.array(puncak_list)
    luar_jendela = float(np.mean((puncak_arr < 1.0) | (puncak_arr > 2.0)) * 100)
    print(f"\n3. Posisi Puncak Energi dalam Klip 2.5 s:")
    print(f"   - Rerata puncak : {puncak_arr.mean():.2f} s (median {np.median(puncak_arr):.2f} s)")
    print(f"   - Di luar 1.0-2.0 s: {luar_jendela:.1f}% kondisi")

    # 4. Sidik Blok vs Jarak
    print("\n4. Distribusi Jarak per Blok (Cek Sidik Blok):")
    for b, cnt in sorted(blok_jarak.items()):
        isi = ", ".join(f"{k}:{v}" for k, v in sorted(cnt.items()))
        print(f"   - Blok {b}: {isi}")

    # 5. Cakupan Audio & Berkas Hilang
    ringkas_path = DATA_DIR / "ringkasan_pemotongan.csv"
    print(f"\n5. Kelengkapan Berkas & Cakupan Audio:")
    print(f"   - Berkas audio hilang: {hilang}")
    if ringkas_path.exists():
        ringkas = list(csv.DictReader(ringkas_path.open(encoding="utf-8")))
        kurang = [r for r in ringkas if float(r["cakupan_audio"]) < 1.0]
        print(f"   - Kondisi cakupan < 100%: {len(kurang)}/{len(ringkas)}")


if __name__ == "__main__":
    main()