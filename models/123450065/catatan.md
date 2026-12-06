# Catatan model 123450065 — Transformer encoder (`trf`)

## Arsitektur
Spektrogram log-mel `64 x 101` dibaca sebagai urutan 101 bingkai waktu (tiap bingkai 64 pita).
Pada Sprint 2 ditambahkan praproses **CMVN per ucapan** (mengurangi rata-rata log-mel tiap kondisi
sebelum standarisasi ulang dari data latih) untuk menghilangkan bias level global akibat AGC.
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

## Pencarian hyperparameter (Sprint 2 — Status L3)
Sesuai arahan pembimbing untuk Status L3, **tidak dilakukan *grid search* hyperparameter** pada data
primer yang sinyalnya hampir hilang. Konfigurasi tetap: lr `1e-3`, batch `16`, `15` epoch,
`d_model` `64`, `4` head, `2` lapis, dengan penyempurnaan pada penghapusan level global (CMVN)
berdasarkan temuan diagnostik Sprint 1.

## Diagnostik level suara per jarak (`P01–P04`, `P05` tidak disentuh)
Dijalankan lewat `PYTHONHASHSEED=0 python models/123450065/ablation.py --seed 1` (`data_hash`: `ffebe59be53b2e127336c283cfbfa3ce`):

| Kelompok | Jarak | n | RMS dBFS (rerata ± sb) | Puncak dBFS (rerata ± sb) | Fraksi nol rerata |
|---|---|---|---|---|---|
| Latih (P01–P03) | 1 m | 45 | -91.28 ± 50.72 | -80.29 ± 55.90 | 33.93% |
| Latih (P01–P03) | 2 m | 45 | -87.28 ± 44.96 | -75.05 ± 49.31 | 30.46% |
| Latih (P01–P03) | 3 m | 45 | -93.86 ± 53.19 | -83.17 ± 58.61 | 33.95% |
| Validasi (P04) | 1 m | 15 | -140.52 ± 64.10 | -131.94 ± 73.09 | 78.09% |
| Validasi (P04) | 2 m | 15 | -139.62 ± 64.78 | -132.04 ± 72.78 | 74.90% |
| Validasi (P04) | 3 m | 15 | -110.15 ± 63.67 | -100.25 ± 70.67 | 48.07% |
| Non-hening (<50% nol) | 1 m | 33 | -67.42 ± 2.67 | -54.76 ± 4.48 | 9.84% |
| Non-hening (<50% nol) | 2 m | 36 | -67.23 ± 2.30 | -54.79 ± 3.22 | 7.43% |
| Non-hening (<50% nol) | 3 m | 40 | -66.64 ± 4.46 | -53.67 ± 5.61 | 10.74% |

## Ablation (3 variasi, `seed=1`)

### 1. Bukti AGC — Fitur level (dBFS) saja vs MFCC / Log-mel
| Varian | val_acc | val_macro_f1 | Keterangan |
|---|---|---|---|
| `L0_dbfs_logreg` | 0.2667 | 0.2123 | Hanya RMS + puncak dBFS (regresi logistik) |
| `L0_dbfs_rf` | 0.2222 | 0.1856 | Hanya RMS + puncak dBFS (Random Forest) |
| `L1_mfcc_logreg` | 0.2889 | 0.2112 | MFCC mean+std tanpa fitur ruang |
| `L1_trf_logmel` | 0.3333 | 0.2746 | Transformer Log-mel `64x101` (Sprint 1) |

**Kesimpulan:** Petunjuk level (`dBFS`) saja maupun MFCC standar menghasilkan skor di bawah tebakan acak (`0.1856–0.2746`), mendukung temuan bahwa AGC menghapus perbedaan kekerasan antar-jarak (`-67.4` s.d. `-66.6 dBFS` pada sampel non-hening) sementara `P04` didominasi sampel nol pada `1 m` dan `2 m`.

### 2. Fitur standar vs fitur ruang (tanpa petunjuk level global)
| Varian | val_acc | val_macro_f1 | Keterangan |
|---|---|---|---|
| `F0_trf_logmel` | 0.3333 | 0.2746 | Log-mel standar (Sprint 1) |
| `F0_trf_cmvn` | 0.4222 | 0.4044 | Log-mel tanpa level global (CMVN per ucapan) |
| `F1_trf_ruang_saja` | 0.4222 | 0.3949 | Hanya 6 fitur ruang/gema (`6x101`) |
| `F1_trf_cmvn_ruang` | 0.2000 | 0.1911 | Log-mel CMVN + 6 fitur ruang (`70x101`) |

Uji kestabilan pada `seed 1 / 2 / 3` (`val_macro_f1`):
- `F0_trf_logmel`: `0.2746 / 0.3012 / 0.2996` (rerata `0.2918`)
- `F0_trf_cmvn`: `0.4044 / 0.3927 / 0.3173` (rerata `0.3715`)
- `F1_trf_ruang_saja`: `0.3949 / 0.3070 / 0.3019` (rerata `0.3346`)
- `F1_trf_cmvn_ruang`: `0.1911 / 0.3361 / 0.3658` (rerata `0.2977`)

**Kesimpulan:** Menghapus bias level global lewat CMVN (`F0_trf_cmvn`) meningkatkan performa secara konsisten di ketiga seed dibanding Log-mel standar, sedangkan penambahan 6 fitur ruang mentah belum stabil pada data kecil (135 latih) dan tetap terbatas oleh tingginya sampel hening.

### 3. Validasi acak per ucapan vs lintas blok/penutur & kontrol label acak
| Varian | val_acc | val_macro_f1 | Keterangan |
|---|---|---|---|
| `B0_acak_ucapan` | 0.2222 | 0.2037 | Acak per ucapan di `P01–P04` (bocor blok/penutur) |
| `B1_lintas_blok` | 0.2000 | 0.2191 | Lintas blok penuh (blok val `[10, 12, 1]`) |
| `B1_lintas_penutur` | 0.3333 | 0.2746 | Protokol resmi (`P01–P03` latih, `P04` val) |
| `Kontrol_label_acak` | 0.3778 | 0.3032 | Split resmi dengan `y_train` diacak |

**Kesimpulan:** Pada protokol `asli` tanpa CMVN, skor split resmi (`0.2746`) tidak melampaui kontrol label acak (`0.3032`) dan validasi acak/lintas blok juga tetap di kisaran acak, menandakan sinyal jarak di jendela `1.0–2.0 s` sangat lemah.

## Hasil 3 seed konfigurasi akhir (`run.py` + CMVN)
Dijalankan dengan `PYTHONHASHSEED=0 python models/123450065/run.py --seed <1|2|3>` (`data_hash`: `ffebe59be53b2e127336c283cfbfa3ce`, perangkat: `cpu laptop`, durasi seed 3: `4.4 s`):

| Seed | val_acc | val_macro_f1 |
|---|---|---|
| 1 | 0.4222 | 0.4044 |
| 2 | 0.4000 | 0.3927 |
| 3 | 0.4000 | 0.3173 |
| **Rerata ± sb** | **0.4074 ± 0.0128** | **0.3715 ± 0.0473** |

*Catatan jujur (Status L3):* Meskipun CMVN konsisten memperbaiki `val_macro_f1` dari `0.2918` (Sprint 1) menjadi `0.3715 ± 0.0473`, nilainya masih dekat tebakan acak (`0.33`) karena AGC meratakan level antar-jarak, 73.3% puncak ucapan berada di luar jendela `1.0–2.0 s`, dan 75–80% sampel `P04` pada `1 m` dan `2 m` bernilai nol. Data uji (`P05` / `--final`) tidak dievaluasi pada Sprint 2.

## Catatan eksekusi Sprint 1
| Data | Perintah | val_macro_f1 |
|---|---|---|
| Simulasi (225 kondisi) | `python models/123450065/run.py --seed 1 / 2 / 3` | 0.9778 / 0.8301 / 0.8611 |
| Primer meja 18 Nov, mode `asli`, `data_hash` `ffebe59b…` | `python models/123450065/run.py --seed 1` | **0.2746** (val_acc 0.3333) |
