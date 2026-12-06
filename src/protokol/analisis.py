"""Audit kesesuaian ``data_hash`` dan ringkasan ``results/*/metrics.json`` Tim 27 (Sprint 2).

Jalankan setelah ``python run_all.py --seeds 1 2 3``:
    python -m src.protokol.analisis
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from src.common import manifest, split

AKAR = manifest.AKAR
RESULTS_DIR = AKAR / "results"
OUT_PATH = AKAR / "reports" / "analisis_protokol.md"


def ekstrak_skor(data: dict) -> tuple[float | None, float | None, int]:
    """Ambil (rerata, sd, n_seed) macro_f1 dari skema src.common.evaluate maupun variasi lain."""
    if "per_seed" in data and isinstance(data["per_seed"], list) and data["per_seed"]:
        vals = [float(s["macro_f1"]) for s in data["per_seed"] if "macro_f1" in s]
        if vals:
            ddof = 1 if len(vals) > 1 else 0
            return float(np.mean(vals)), float(np.std(vals, ddof=ddof)), len(vals)
    metrik = data.get("metrik")
    if isinstance(metrik, dict) and "val_macro_f1" in metrik:
        return float(metrik["val_macro_f1"]), 0.0, 1
    if "macro_f1" in data:
        return float(data["macro_f1"]), 0.0, 1
    if "val" in data and isinstance(data["val"], dict) and "macro_f1" in data["val"]:
        return float(data["val"]["macro_f1"]), 0.0, 1
    return None, None, 0


def main() -> None:
    hash_target = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    baris = [
        "# Audit Protokol & Artefak `results/*/metrics.json` — Tim 27 (Sprint 2)",
        "",
        f"- `data_hash` protokol aktif: `{hash_target}`",
        "- Catatan: tabel komparasi 3 seed (`rerata ± sb`) berada di `reports/hasil_komparasi.md` (hasil `run_all.py`).",
        "",
        "| Jalur / Folder | Model | Seed Terakhir | `val_acc` | `val_macro_f1` | `data_hash` | Status Hash |",
        "|---|---|---:|---:|---:|---|---|",
    ]

    ditemukan = 0
    for mfile in sorted(RESULTS_DIR.glob("*/metrics.json")):
        jalur = mfile.parent.name
        data = json.loads(mfile.read_text(encoding="utf-8"))
        mu, _, _ = ekstrak_skor(data)
        metrik = data.get("metrik") if isinstance(data.get("metrik"), dict) else {}
        val_acc = metrik.get("val_acc")
        seed_akhir = data.get("seed", "-")
        model = data.get("model", "-")
        h_file = data.get("data_hash", "-")
        cocok = "COCOK" if h_file == hash_target else "BEDA"
        acc_str = f"{float(val_acc):.4f}" if val_acc is not None else "N/A"
        f1_str = f"{mu:.4f}" if mu is not None else "N/A"
        baris.append(f"| `{jalur}` | `{model}` | {seed_akhir} | {acc_str} | {f1_str} | `{h_file}` | {cocok} |")
        ditemukan += 1

    if ditemukan == 0:
        baris.append("| *(belum ada metrics.json)* | - | - | - | - | - | - |")

    isi = "\n".join(baris) + "\n"
    OUT_PATH.write_text(isi, encoding="utf-8")
    print(isi)
    print(f"Tersimpan ke {OUT_PATH}")


if __name__ == "__main__":
    main()
