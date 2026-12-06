"""Uji protokol pemotong & pemisah data Tim 27."""
from __future__ import annotations

import numpy as np

from src.protokol import data as protokol_data
from src.protokol import pemotong_primer


def test_tidak_ada_irisan_partisipan() -> None:
    tr = set(protokol_data.PARTISIPAN_LATIH)
    va = set(protokol_data.PARTISIPAN_VAL)
    te = set(protokol_data.PARTISIPAN_UJI)
    assert tr.isdisjoint(va), f"Irisan latih-val: {tr & va}"
    assert tr.isdisjoint(te), f"Irisan latih-uji: {tr & te}"
    assert va.isdisjoint(te), f"Irisan val-uji: {va & te}"


def test_ambil_segmen_panjang_dan_cakupan() -> None:
    sr = pemotong_primer.SR_ASAL
    potongan = [(0.0, np.ones(sr * 2, dtype=np.float32))]
    # Ambil 2.5 s dari potongan 2.0 s -> 0.5 s sisanya harus nol, cakupan 0.8
    seg, cakupan = pemotong_primer.ambil_segmen(potongan, t0=0.0, durasi=2.5)
    assert len(seg) == int(round(2.5 * sr))
    assert np.isclose(cakupan, 0.8, atol=1e-3)
    assert np.all(seg[sr * 2 :] == 0.0)


def test_muat_bentuk_dan_normalisasi() -> None:
    if not (protokol_data.DATA_DIR / "label.csv").exists():
        return
    X_tr, y_tr, X_va, y_va, X_te, y_te = protokol_data.muat()
    assert X_tr.ndim == 3 and X_tr.shape[1:] == (64, 101)
    assert X_va.shape[1:] == (64, 101)
    assert X_te.shape[1:] == (64, 101)
    assert not np.isnan(X_tr).any() and not np.isnan(X_va).any()
    # Normalisasi dihitung dari data latih saja
    assert abs(float(X_tr.mean())) < 1e-3
    assert abs(float(X_tr.std()) - 1.0) < 1e-2