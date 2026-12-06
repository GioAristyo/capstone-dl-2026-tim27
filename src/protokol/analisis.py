"""Komparasi otomatis hasil seluruh jalur Tim 27 -> reports/hasil_komparasi.md.

Jalankan:
    python -m src.protokol.analisis
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from src.common import manifest, split

AKAR = manifest.AKAR
RESULTS_DIR = AKAR / "results"
OUT_PATH = AKAR / "reports" / "hasil_komparasi.md"


def ekstrak_skor(data: dict) -> tuple[float | None, float | None, int]:
    """Ambil (rerata, sd, n_seed) macro_f1 dari berbagai struktur metrics.json."""
    if "per_seed" in data and isinstance(data["per_seed"], list) and data["per_seed"]:
        vals = [float(s["macro_f1"]) for s in data["per_seed"] if "macro_f1" in s]
        if vals:
            return float(np.mean(vals)), float(np.std(vals)), len(vals)
    if "macro_f1" in data:
        return float(data["macro_f1"]), 0.0, 1
    if "val" in data and isinstance(data["val"], dict) and "macro_f1" in data["val"]:
        return float(data["val"]["macro_f1"]), 0.0, 1
    return None, None, 0


def main() -> None:
    hash_target = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    baris = [
        "# Hasil Komparasi Model — Tim 27 (Sprint 2)",
        "",
        f"- `data_hash` protokol aktif: `{hash_target}`",
        "",
        "| Jalur / Folder | Macro-F1 (rerata ± sd) | Jumlah Seed | `data_hash` | Status Hash |",
        "|---|---:|---:|---|---|",
    ]

    ditemukan = 0
    for mfile in sorted(RESULTS_DIR.glob("*/metrics.json")):
        jalur = mfile.parent.name
        data = json.loads(mfile.read_text(encoding="utf-8"))
        mu, sd, n_seed = ekstrak_skor(data)
        h_file = data.get("data_hash", "-")
        cocok = "COCOK" if h_file == hash_target else "BEDA"
        skor_str = f"{mu:.4f} ± {sd:.4f}" if mu is not None else "N/A"
        baris.append(f"| `{jalur}` | {skor_str} | {n_seed} | `{h_file}` | {cocok} |")
        ditemukan += 1

    if ditemukan == 0:
        baris.append("| *(belum ada metrics.json)* | - | 0 | - | - |")

    isi = "\n".join(baris) + "\n"
    OUT_PATH.write_text(isi, encoding="utf-8")
    print(isi)
    print(f"Tersimpan ke {OUT_PATH}")


if __name__ == "__main__":
    main()