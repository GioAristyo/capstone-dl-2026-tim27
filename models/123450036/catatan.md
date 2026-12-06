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