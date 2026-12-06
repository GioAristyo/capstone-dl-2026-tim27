"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...]

Menjalankan pembanding non-DL/baseline dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed,
lalu merakit ``reports/hasil_komparasi.md`` (ringkasan rerata ± simpangan baku dan rincian per seed)
dari ``results/*/metrics.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def _rerata_sb(nilai: list[float]) -> str:
    """Format daftar angka menjadi 'rerata ± sb' (simpangan baku sampel bila n > 1)."""
    if not nilai:
        return "—"
    rerata = sum(nilai) / len(nilai)
    if len(nilai) == 1:
        return f"{rerata:.4f} ± 0.0000"
    var = sum((x - rerata) ** 2 for x in nilai) / (len(nilai) - 1)
    return f"{rerata:.4f} ± {math.sqrt(var):.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()

    # Pembanding non-DL tim (MFCC rata-rata & simpangan + RF/SVM) menggantikan baseline starter bila ada;
    # keduanya menulis ke results/baseline/metrics.json, jadi hanya salah satu yang dijalankan.
    pembanding = (AKAR / "src" / "protokol" / "pembanding_non_dl.py").exists()
    ringkas_bl: list[dict] = []
    if not a.tanpa_baseline:
        modul = "src.protokol.pembanding_non_dl" if pembanding else "src.common.baseline"
        for s in a.seeds:
            perintah_bl = [sys.executable, "-m", modul, "--seed", str(s)]
            if pembanding and a.final and s == a.seeds[-1]:
                perintah_bl.append("--final")
            jalankan(perintah_bl)
            bl_path = AKAR / "results" / "baseline" / "metrics.json"
            if bl_path.exists():
                ringkas_bl.append(json.loads(bl_path.read_text("utf-8")))

    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                     and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
    ringkas: dict[str, list[dict]] = {}
    for m in anggota:
        for s in a.seeds:
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                perintah.append("--final")
            jalankan(perintah)
            hasil = json.loads((AKAR / "results" / m.name / "metrics.json").read_text("utf-8"))
            ringkas.setdefault(m.name, []).append(hasil)

    baris_ringkas = [
        "## Ringkasan (rerata ± simpangan baku)",
        "",
        "| NIM | Model | n_seed | val_acc | val_macro_f1 | test_acc | durasi rerata (s) | perangkat | data_hash |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    baris_detail = [
        "## Rincian per seed",
        "",
        "| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat | data_hash |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    semua_entri: list[tuple[str, str, list[dict]]] = []
    if ringkas_bl:
        label_bl = "MFCC + RF/SVM (pembanding non-DL)" if pembanding else "baseline starter"
        semua_entri.append(("baseline", label_bl, ringkas_bl))
    for nim, daftar in ringkas.items():
        label_model = daftar[-1].get("model", "") if daftar else ""
        semua_entri.append((nim, label_model, daftar))

    daftar_hash: set[str] = set()
    for nim, label_model, daftar in semua_entri:
        accs = [float(h["metrik"]["val_acc"]) for h in daftar]
        f1s = [float(h["metrik"]["val_macro_f1"]) for h in daftar]
        durs = [float(h.get("durasi_detik", 0.0)) for h in daftar]
        test_accs = [h["metrik"].get("test_acc") for h in daftar if "test_acc" in h["metrik"]]
        test_str = f"{float(test_accs[-1]):.4f}" if test_accs else "—"
        perangkat = daftar[-1].get("perangkat", "")
        dh = daftar[-1].get("data_hash", "")
        if dh:
            daftar_hash.add(dh)
        baris_ringkas.append(
            f"| {nim} | {label_model} | {len(daftar)} | {_rerata_sb(accs)} | {_rerata_sb(f1s)} | "
            f"{test_str} | {sum(durs) / len(durs):.1f} | {perangkat} | `{dh[:8]}…` |"
        )
        for h in daftar:
            mt = h["metrik"]
            dh_i = h.get("data_hash", "")
            if dh_i:
                daftar_hash.add(dh_i)
            t_i = mt.get("test_acc")
            t_i_str = f"{float(t_i):.4f}" if t_i is not None else "—"
            baris_detail.append(
                f"| {nim} | {label_model} | {h['seed']} | {mt['val_acc']:.4f} | {mt['val_macro_f1']:.4f} | "
                f"{t_i_str} | {h.get('durasi_detik', 0):.1f} | {h.get('perangkat', '')} | `{dh_i[:8]}…` |"
            )

    catatan_hash = f"Konsistensi `data_hash`: {', '.join(sorted(daftar_hash)) or '—'}"
    if len(daftar_hash) > 1:
        catatan_hash += " (**PERINGATAN: terdapat lebih dari satu `data_hash`!**)"

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    isi = (
        "# Hasil komparasi (dibangkitkan run_all.py)\n\n"
        + catatan_hash
        + "\n\n"
        + "\n".join(baris_ringkas)
        + "\n\n"
        + "\n".join(baris_detail)
        + "\n"
    )
    out.write_text(isi, encoding="utf-8")
    print("tabel komparasi →", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
