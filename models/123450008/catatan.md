# Catatan model 123450008

## Alasan optimizer
Menggunakan `AdamW` (`lr=1e-3`) pada parameter yang dilatih (`conv1`, `layer3`, `layer4`, dan kepala klasifikasi ResNet-18 pretrained). `AdamW` dipilih karena adaptif terhadap skala gradien fitur spektrogram Log-Mel (`64x101`) dan memisahkan *weight decay* dari pembaruan momen gradien sehingga lebih stabil pada ukuran data latih kecil (135 kondisi).

## Regularisasi
1. **Dropout (`p=0.3`)** pada kepala klasifikasi (`nn.Sequential(nn.Dropout(0.3), nn.Linear(...))`) untuk mengurangi ketergantungan pada neuron tertentu.
2. **Weight decay (`1e-4`)** melalui `AdamW` untuk menahan pembesaran bobot.
3. **Pembekuan layer awal (`layer1` dan `layer2`)** agar fitur dasar dari bobot pretrained tidak *overfit* ke *noise* data latih.

## Pencarian hyperparameter (tabel)
Sesuai protokol **Status L3** pada `src/protokol/PROTOKOL.md`, *hyperparameter tuning* / *grid search* **tidak dilakukan** di Sprint 2 karena sinyal audio pada data primer (`mode asli`, `data_hash` `ffebe59be53b2e127336c283cfbfa3ce`) hampir hilang (97,3%–100% kondisi `< -55 dB`, P04 didominasi hening). Konfigurasi tetap menggunakan pengaturan baseline Sprint 1:

| Parameter | Nilai | Keterangan |
|---|---:|---|
| Optimizer | `AdamW` | Tetap (tanpa *grid search*, Status L3) |
| Learning rate | `1e-3` | Tetap |
| Weight decay | `1e-4` | Tetap |
| Dropout | `0.3` | Tetap |
| Batch size / Epoch | `16` / `10` | Tetap, `cpu laptop`, `PYTHONHASHSEED=0` |

## Ablation (>= 2)
Dijalankan dengan 1 seed (`PYTHONHASHSEED=0`) lewat `models/123450008/ablation.py` tanpa menyentuh data uji (`--final` / P05):

| Varian Ablation | Macro-F1 | Akurasi | Durasi (s) | Kesimpulan (1 kalimat) |
|---|---:|---:|---:|---|
| L0: Energi saja (mean+std) | 0.3120 | 0.3333 | 0.2 | Fitur energi sederhana saja sudah setara acak karena AGC meratakan kekerasan suara antar jarak. |
| L1/T0/B1: ResNet-18 Pretrained (freeze L1-L2, lintas P04) | 0.2507 | 0.2889 | 20.7 | Melatih `layer3-4` justru turun di bawah acak karena *overfit* ke *noise* dan ~80% sampel hening pada P04. |
| T1: ResNet-18 Scratch (`weights=None`) | 0.2436 | 0.3333 | 22.7 | Pelatihan dari nol menghasilkan skor paling rendah karena data latih kecil dan sinyal lemah. |
| T2: ResNet-18 Linear Probe (freeze semua backbone) | 0.3902 | 0.4222 | 4.5 | Membekukan seluruh *backbone* sedikit lebih stabil dan 4,5x lebih cepat karena menekan *overfitting* pada *noise*. |
| B0: ResNet-18 Validasi Acak (80/20 P01-P04) | 0.2059 | 0.2222 | 18.9 | Pada split acak performa tetap jatuh, menegaskan minimnya sinyal diskriminatif pada jendela 1.0–2.0 s. |

## Hasil 3 seed konfigurasi akhir
Sesuai aturan **Status L3** di `src/protokol/PROTOKOL.md`, karena performa validasi masih berada di sekitar tebakan acak (`±0,33`), evaluasi konfigurasi akhir dijalankan **1 seed + catatan diagnostik** (bukan 3 seed penuh) dan data uji (`--final` / P05) tidak disentuh:

| Seed | `val_macro_f1` | `val_acc` | Perangkat | `data_hash` |
|---:|---:|---:|---|---|
| 1 | 0.2507 | 0.2889 | `cpu laptop` | `ffebe59be53b2e127336c283cfbfa3ce` |

- **Berkas hasil:** `results/123450008/metrics.json` (ditulis lewat `src.common.evaluate`).
- **Diagnostik:** Skor yang setara acak konsisten dengan temuan `src.protokol.mutu` (97,3%–100% kondisi lemah `< -55 dB`, P04 memiliki 82,6% sampel nol di blok 1 m & 79,8% di blok 2 m, serta 73,3% puncak energi berada di luar jendela 1.0–2.0 s).