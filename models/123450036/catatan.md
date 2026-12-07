# Catatan Model — 123450036

## 1. Tujuan dan alur model

Model yang digunakan adalah **2D Convolutional Neural Network (`SpektrogramCNN`)** pada spektrogram Log-mel untuk mengklasifikasikan jarak menjadi tiga kelas (`num_classes=3`).

Alur pemrosesan pada `models/123450036/run.py`:
1. Menetapkan seed deterministik awal untuk `torch` dan `numpy` dari argumen `--seed`.
2. Memuat data melalui `src.protokol.data.muat()` (`Xtr, ytr, Xva, _, Xte, _`), lalu menambahkan dimensi channel (`unsqueeze(1)`) sehingga masukan bertipe `float32` berbentuk `(N, 1, 64, 101)` dan label bertipe `int64`.
3. Melatih `SpektrogramCNN` menggunakan optimizer `Adam` dan `CrossEntropyLoss` selama **15 epoch** dengan `batch_size = 16` (pengacakan batch tiap epoch menggunakan `torch.randperm`).
4. Melakukan inferensi dalam mode `eval()` (`torch.no_grad()`) untuk memperoleh prediksi validasi via `argmax(1)` dan menyimpan `results/123450036/pred_val.npy`.
5. Memanggil `src.common.evaluate` dengan `--nim 123450036`, `--model cnn`, `--seed`, `--pred-val`, `--durasi`, dan `--perangkat` (serta `--pred-test` ke `results/123450036/pred_test.npy` hanya jika `--final` diaktifkan dan `Xte` tersedia).

## 2. Bentuk masukan dan keluaran

Berdasarkan `data.muat()` dan `run.py`, bentuk tensor pada tiap tahap adalah sebagai berikut.

| Tahap | Bentuk | Keterangan |
|---|---|---|
| Masukan train / val setelah `unsqueeze(1)` | `(N, 1, 64, 101)` | `dtype=torch.float32`, 1 channel spektrogram Log-mel `64 × 101` |
| Label train (`ytr_t`) | `(N,)` | `dtype=torch.int64`, 3 kelas |
| Output `self.features` (setelah `AdaptiveAvgPool2d((4, 4))`) | `(B, 64, 4, 4)` | 64 channel spasial `4 × 4` |
| Setelah `Flatten()` | `(B, 1024)` | `64 * 4 * 4 = 1024` fitur |
| Logit classifier | `(B, 3)` | 3 skor kelas (di `run.py` dicetak untuk 5 sampel awal val: `(5, 3)`) |
| Prediksi validasi (`pred_val.npy`) | `(45,)` pada run seed 1 | Label kelas hasil `argmax(1)` (`n_val = 45`) |

## 3. Arsitektur CNN

Konfigurasi berikut sesuai dengan definisi `SpektrogramCNN` pada `models/123450036/run.py`.

| Komponen | Konfigurasi |
|---|---|
| Blok fitur 1 | `Conv2d(1, 16, kernel_size=3, padding=1)` → `BatchNorm2d(16)` → `ReLU` → `MaxPool2d(2, 2)` |
| Blok fitur 2 | `Conv2d(16, 32, kernel_size=3, padding=1)` → `BatchNorm2d(32)` → `ReLU` → `MaxPool2d(2, 2)` |
| Blok fitur 3 | `Conv2d(32, 64, kernel_size=3, padding=1)` → `BatchNorm2d(64)` → `ReLU` → `AdaptiveAvgPool2d((4, 4))` |
| Classifier | `Flatten()` → `Dropout(0.3)` → `Linear(1024, 64)` → `ReLU` → `Linear(64, 3)` |
| Fungsi loss | `nn.CrossEntropyLoss()` |

## 4. Optimizer dan konfigurasi pelatihan

| Parameter | Nilai implementasi |
|---|---|
| Optimizer | `torch.optim.Adam` |
| Learning rate (`lr`) | `1e-3` (`0.001`) |
| Weight decay | `1e-4` (`0.0001`) |
| Dropout | `0.3` (pada classifier sebelum `Linear(1024, 64)`) |
| Batch size | `16` |
| Jumlah epoch | `15` (tetap, tanpa *early stopping* atau pemulihan bobot terbaik) |
| Perangkat default (`--perangkat`) | `"cpu laptop"` |

## 5. Hasil eksperimen

Hasil berikut dicatat dari `results/123450036/metrics.json` untuk evaluasi validasi (`n_val = 45`, `n_test = 0`, `data_hash = ffebe59be53b2e127336c283cfbfa3ce`).

| Seed | Durasi (detik) | Perangkat | Validation accuracy (`val_acc`) | Validation macro-F1 (`val_macro_f1`) | Catatan |
|---:|---:|---|---:|---:|---|
| 1 | 3.5 | `cpu laptop` | 0.422222 (42.22%) | 0.37037 (37.04%) | `n_val = 45`, `n_test = 0` |

## 6. Cara menjalankan dan keluaran program

Eksperimen validasi dijalankan dengan perintah:

```bash
python models/123450036/run.py --seed 1 

# Catatan Eksperimen Sprint 2 — Jalur CNN & Pembanding non-DL
**Anggota:** Rosalia Siregar (`123450036`)  
**Status Protokol:** Status L3 (`data_hash`: `ffebe59be53b2e127336c283cfbfa3ce`)

---

## 1. Jalur CNN (Model Deep Learning)

### Konfigurasi Arsitektur & Pelatihan
* **Optimizer:** `Adam (lr=1e-3)` — dipilih karena mampu menyesuaikan pembaruan gradien secara adaptif pada fitur spektrogram Log-mel dengan ukuran sampel latih kecil (`135` sampel).
* **Regularisasi:** `Dropout (p=0.3)` pada lapisan *classifier* dan `Weight Decay (1e-4)` pada optimizer — diterapkan untuk menahan *overfitting* cepat terhadap sampel latih.
* **Perangkat & Durasi:** Dijalankan pada `cpu laptop` dengan `PYTHONHASHSEED=0` (durasi < 1 menit per run, di bawah batas maksimal 20 menit CPU).

### Eksperimen Ablation CNN (1 Seed)

| Varian | Deskripsi Fitur / Perlakuan | F1-Makro | Galat Rata-rata (m) | Kesimpulan (1 Kalimat) |
|---|---|---|---|---|
| **L0** | Hanya fitur level energi (rerata & simpangan baku) | `0.2677` | `1.0667` | Skor di bawah tebakan acak (`0.33`) membuktikan AGC menghapus petunjuk kekerasan suara antar jarak. |
| **L1 / F0** | Spektrogram Log-mel penuh (`(1, 64, 101)`) standar | `0.4004` | `0.8000` | Pola spektral pada 2D-CNN mampu menangkap sedikit perbedaan karakteristik jarak pada seed 1 (`0.4004`). |
| **F1** | Spektrogram Log-mel + fitur ruang (proksi DRR & rasio frekuensi) | `0.3727` | `0.7333` | Penambahan fitur ruang menurunkan galat rata-rata menjadi `0.7333 m`, namun F1-makro sedikit turun akibat ukuran sampel validasi yang kecil (`45` sampel). |

**Distribusi Level Energi Normalisasi per Jarak (Seluruh Sampel Latih & Validasi):**
| Jarak | Jumlah Sampel | Rerata Level | Simpangan Baku | Keterangan |
|---|---|---|---|---|
| **1 m** | `60` | `-0.18` | `0.98` | Terkompresi oleh AGC peramban |
| **2 m** | `60` | `-0.10` | `0.99` | Selisih level nyaris datar terhadap 1 m |
| **3 m** | `60` | `-0.08` | `1.00` | Tidak ada penurunan energi signifikan meski jarak bertambah |

### Hasil Konfigurasi Akhir CNN (3 Seed: 1, 2, 3)
* **Seed 1:** `val_acc = 0.4222`, `val_macro_f1 = 0.4004`
* **Seed 2:** `val_acc = 0.3333`, `val_macro_f1 = 0.3075`
* **Seed 3:** `val_acc = 0.4000`, `val_macro_f1 = 0.3205`
* **Rerata ± SB (`val_macro_f1`):** `0.3428 ± 0.0503` (tercatat otomatis di `results/123450036/metrics.json`).
* **Diagnostik Status L3:** Rerata F1-makro 3 seed (`0.3428`) berada tepat di sekitar tebakan acak (`0.33`). Logits pada sampel validasi (seperti sampel indeks 1–3 yang menghasilkan logits identik) mengonfirmasi banyaknya sampel hening/nol pada blok validasi serta hilangnya petunjuk level akibat AGC, sehingga arsitektur tidak di-*grid-search* lebih lanjut.

---

## 2. Pembanding non-DL (`results/baseline/metrics.json`)

### Konfigurasi Model
* **Algoritma:** `RandomForestClassifier (n_estimators=100, class_weight="balanced")`
* **Perangkat & Durasi:** `cpu laptop`, `PYTHONHASHSEED=0` (< 5 detik per run).

### Eksperimen Ablation non-DL (1 Seed)
| Varian | Deskripsi Fitur / Perlakuan | F1-Makro | Galat Rata-rata (m) | Kesimpulan (1 Kalimat) |
|---|---|---|---|---|
| **Base-0** | Statistik spektral dasar (rerata & simpangan baku per pita frekuensi) | `0.2825` | `1.1111` | Model non-DL berbasis statistik spektral berada di bawah tebakan acak akibat kompresi AGC. |
| **Base-1** | Statistik spektral + Fitur ruang (proksi DRR & rasio energi frekuensi) | `0.2792` | `1.1111` | Penambahan fitur ruang pada model berbasis pohon belum mampu mengangkat performa di atas tebakan acak pada data kecil. |

### Hasil Konfigurasi Akhir non-DL (3 Seed: 1, 2, 3)
* **Seed 1:** `val_acc = 0.2889`, `val_macro_f1 = 0.2792`
* **Seed 2:** `val_acc = 0.3111`, `val_macro_f1 = 0.2985`
* **Seed 3:** `val_acc = 0.2667`, `val_macro_f1 = 0.2642`
* **Rerata ± SB (`val_macro_f1`):** `0.2806 ± 0.0172` (dicatat di `results/baseline/metrics.json` sebagai batas bawah tabel komparasi tim).