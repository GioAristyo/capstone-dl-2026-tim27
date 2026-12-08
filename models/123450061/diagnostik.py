from pathlib import Path
import json
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NIM = "123450061"

VARIAN = [
    "agc_L0_dbfs",
    "agc_L1_mfcc_AE",
    "ruang_F0_AE",
    "ruang_F1_AE",
]

LABEL = {
    0: "1 meter",
    1: "2 meter",
    2: "3 meter",
}


def baca_artefak(nama):
    folder = ROOT / "results" / NIM / "sprint2" / nama
    path_metrik = folder / "metrics.json"
    path_prediksi = folder / "pred_val.npy"

    if not path_metrik.exists() or not path_prediksi.exists():
        raise FileNotFoundError(
            f"Artefak tidak lengkap untuk varian {nama}"
        )

    mulai = time.perf_counter()

    metrik = json.loads(path_metrik.read_text(encoding="utf-8"))
    prediksi = np.load(path_prediksi, allow_pickle=False)

    waktu_baca_ms = (time.perf_counter() - mulai) * 1000
    ukuran = path_metrik.stat().st_size + path_prediksi.stat().st_size

    return metrik, prediksi, waktu_baca_ms, ukuran


def main():
    print("=" * 65)
    print("PURWARUPA DIAGNOSTIK MODEL AE - SPRINT 2")
    print("=" * 65)

    for nama in VARIAN:
        metrik, prediksi, waktu_baca, ukuran = baca_artefak(nama)

        nilai = metrik["metrik"]
        distribusi = np.bincount(prediksi, minlength=3)

        print(f"\nVarian       : {nama}")
        print(f"Accuracy     : {nilai.get('val_acc', 'N/A')}")
        print(f"Macro F1     : {nilai.get('val_macro_f1', 'N/A')}")
        print(f"Jumlah data  : {len(prediksi)}")
        print(f"Ukuran file  : {ukuran} byte")
        print(f"Waktu baca   : {waktu_baca:.3f} ms")

        print("Distribusi prediksi:")
        for kelas, jumlah in enumerate(distribusi):
            print(f"  {LABEL[kelas]}: {jumlah}")

    print("\n" + "=" * 65)
    print("KESIMPULAN DIAGNOSTIK")
    print("=" * 65)
    print("- Artefak yang tersedia adalah metrik dan prediksi validasi.")
    print("- Bobot AE, classifier, dan scaler belum disimpan sebagai model siap inferensi.")
    print("- Skrip ini hanya membaca hasil eksperimen, bukan memprediksi audio baru.")
    print("- Waktu yang diukur adalah waktu membaca artefak, bukan latensi inferensi.")
    print("- Data validasi berasal dari P04 dan tidak mewakili seluruh partisipan.")
    print("- Prediksi F1 menunjukkan kecenderungan pada kelas 2 meter.")
    print("\nSTATUS: BELUM LAYAK UNTUK INFERENSI OPERASIONAL.")
    print("Hasil hanya untuk demonstrasi diagnostik dan evaluasi penelitian.")


if __name__ == "__main__":
    main()
