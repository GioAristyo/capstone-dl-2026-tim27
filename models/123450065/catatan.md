# Catatan model 123450065 — Transformer encoder (`trf`)

## Arsitektur
Spektrogram log-mel `64 x 101` dibaca sebagai urutan 101 bingkai waktu (tiap bingkai 64 pita).
Proyeksi linear 64 → `d_model` 64 + embedding posisi terlatih → 2 lapis `TransformerEncoder`
(4 head, feed-forward 128, GELU) → rata-rata sepanjang waktu → LayerNorm → Dropout → Linear 3 kelas.
Jumlah parameter: **77.891**.

## Alasan optimizer
**AdamW** (lr `1e-3`, weight decay `1e-4`). Transformer peka terhadap skala gradien antar-lapisan;
Adam menyesuaikan laju belajar per parameter sehingga stabil tanpa *warm-up* panjang pada data kecil
(135 data latih). Versi "W" memisahkan weight decay dari pembaruan gradien, jadi regularisasinya
benar-benar bekerja (pada Adam biasa, L2 ikut terskala oleh laju adaptif).

## Regularisasi
- Dropout 0.2 di dalam encoder dan sebelum kepala klasifikasi.
- Weight decay `1e-4` (AdamW).
- Model sengaja kecil (2 lapis, `d_model` 64) karena data latih hanya 135 kondisi.

## Pencarian hyperparameter (tabel)
Sprint 2. Konfigurasi Sprint 1: lr `1e-3`, batch 16, 15 epoch, `d_model` 64, 4 head, 2 lapis.

## Ablation (>= 2)
Sprint 2. Rencana: (1) tanpa embedding posisi, (2) rata-rata waktu vs token [CLS],
(3) kontrol label diacak (memeriksa apakah ada sinyal jarak di data primer).

## Hasil 3 seed konfigurasi akhir
Sprint 2.

## Catatan eksekusi Sprint 1
| Data | Perintah | val_macro_f1 |
|---|---|---|
| Simulasi (225 kondisi) | `python models/123450065/run.py --seed 1 / 2 / 3` | 0.9778 / 0.8301 / 0.8611 |
| Primer meja 18 Nov, mode `asli`, `data_hash` `ffebe59b…` | `python models/123450065/run.py --seed 1` | **0.2746** (val_acc 0.3333) |

Pembanding non-DL tim (MFCC + RF) pada data primer yang sama: val_macro_f1 0.2247.
Pada data primer skor berada di sekitar tebakan acak (≈ 0.33). Penyebabnya dari rekaman (level
ucapan hampir sama di 1/2/3 m, ±70% kondisi lemah/hening), dicatat di `data/CATATAN-SESI.md`.
Sesuai arahan pembimbing (28 Nov), Sprint 1 memakai data apa adanya; perbaikan di Sprint 2.
