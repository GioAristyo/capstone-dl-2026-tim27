# Catatan Model — 123450061

## 1. Tujuan dan alur model

Model yang digunakan adalah **Autoencoder (AE)** untuk mempelajari representasi laten dari fitur Log-Mel Spectrogram. Representasi laten tersebut kemudian digunakan sebagai masukan bagi *linear classifier* untuk mengklasifikasikan jarak menjadi tiga kelas.

Alur pemrosesan:
1. Memuat data sesuai protokol tim melalui `src.protokol.data.muat()`.
2. Mengubah setiap fitur Log-Mel berukuran `(64, 101)` menjadi vektor berdimensi `6464` (*flatten*).
3. Melatih Autoencoder menggunakan *reconstruction loss*.
4. Mengambil representasi laten dari encoder.
5. Melatih *linear classifier* menggunakan representasi laten dan label data latih.
6. Menghasilkan prediksi validasi. Prediksi data uji hanya dibuat ketika program dijalankan dengan argumen `--final`.

## 2. Bentuk masukan dan keluaran

Berdasarkan pemeriksaan `data.muat()` dan keluaran terminal saat menjalankan seed 1, 2, dan 3, pembagian data memiliki bentuk berikut.

| Bagian data | Bentuk fitur Log-Mel (X) | Bentuk label (y) |
|---|---:|---:|
| Latih | `(135, 64, 101)` | `(135,)` |
| Validasi | `(45, 64, 101)` | `(45,)` |
| Uji | `(45, 64, 101)` | `(45,)` |

Setiap sampel memiliki 64 pita mel dan 101 frame. Sebelum masuk ke jaringan, fitur diratakan (*flatten*) sehingga satu sampel memiliki 6464 fitur.

| Tahap | Bentuk |
|---|---:|
| Masukan AE setelah flatten (seluruh data latih) | `(135, 6464)` |
| Masukan satu sampel ke AE | `(1, 6464)` |
| Representasi laten satu sampel | `(1, 128)` |
| Hasil rekonstruksi satu sampel | `(1, 6464)` |
| Logit classifier untuk satu sampel | `(1, 3)` |
| Prediksi validasi | `(45,)` |

Dengan demikian, encoder mengubah 6464 fitur menjadi 128 fitur laten. Decoder merekonstruksi kembali vektor berukuran 6464. *Linear classifier* menerima representasi laten 128 dimensi dan menghasilkan tiga skor kelas untuk setiap sampel; `argmax` digunakan untuk memperoleh label prediksi.

## 3. Arsitektur Autoencoder dan classifier

Konfigurasi berikut sesuai dengan implementasi pada `run.py` yang dijalankan.

| Komponen | Konfigurasi |
|---|---|
| Dimensi input | 6464 (`64 × 101`) |
| Encoder | `Linear(6464, 512)` + ReLU + `Linear(512, 128)` |
| Dimensi representasi laten | 128 |
| Decoder | `Linear(128, 512)` + ReLU + `Linear(512, 6464)` |
| Fungsi aktivasi tersembunyi | ReLU |
| Reconstruction loss AE | Mean Squared Error (`nn.MSELoss`) |
| Classifier | `Linear(128, 3)` |
| Loss classifier | Cross Entropy Loss (`nn.CrossEntropyLoss`) |

## 4. Optimizer dan konfigurasi pelatihan

Optimizer yang digunakan pada Autoencoder dan classifier adalah **Adam**. Konfigurasi yang tercantum pada tabel berikut diambil dari implementasi `run.py`.

| Bagian model | Optimizer | Learning rate | Weight decay |
|---|---|---:|---:|
| Autoencoder | Adam | 0.001 | 0.00001 (`1e-5`) |
| Linear classifier | Adam | 0.001 | 0.0001 (`1e-4`) |

Pelatihan dijalankan menggunakan CPU. Seed PyTorch dan NumPy ditetapkan dari argumen `--seed` untuk membantu reproduksibilitas eksperimen.

## 5. Regularisasi dan penghentian pelatihan

Implementasi menggunakan **weight decay** melalui optimizer Adam. Dropout tidak digunakan pada encoder, representasi laten, maupun decoder.

Penghentian dini (*early stopping*) diterapkan dengan konfigurasi berikut:

| Bagian model | Maksimum epoch | Patience | Dasar pemilihan model terbaik |
|---|---:|---:|---|
| Autoencoder | 100 | 15 | Validation reconstruction loss terendah |
| Linear classifier | 200 | 20 | Validation accuracy tertinggi |

Bobot Autoencoder terbaik dan bobot classifier terbaik dipulihkan sebelum prediksi validasi dibuat.

## 6. Konfigurasi eksperimen

Tabel ini merangkum konfigurasi yang benar-benar digunakan dalam tiga eksperimen, bukan kandidat pencarian hyperparameter.

| Parameter | Nilai implementasi |
|---|---:|
| Input dimension | 6464 |
| Hidden dimension | 512 |
| Latent dimension | 128 |
| Optimizer AE | Adam |
| Learning rate AE | 0.001 |
| Weight decay AE | 0.00001 |
| Reconstruction loss | MSE |
| Batch size AE | 16 |
| Maksimum epoch AE | 100 |
| Patience AE | 15 |
| Optimizer classifier | Adam |
| Learning rate classifier | 0.001 |
| Weight decay classifier | 0.0001 |
| Loss classifier | Cross Entropy Loss |
| Maksimum epoch classifier | 200 |
| Patience classifier | 20 |
| Perangkat | CPU |
| Seed eksperimen | 1, 2, dan 3 |

## 7. Hasil eksperimen tiga seed

Hasil berikut dicatat dari keluaran terminal saat menjalankan `run.py` dengan seed 1, 2, dan 3.

| Seed | Epoch AE saat berhenti | Train loss yang tercetak | Best validation reconstruction loss | Validation accuracy | Validation macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 39 | 0.048609 | 0.075049 | 0.933333 (93.33%) | 0.93266 (93.27%) |
| 2 | 49 | 0.044949 | 0.078817 | 1.000000 (100%) | 1.00000 (100%) |
| 3 | 43 | 0.049730 | 0.076903 | 1.000000 (100%) | 1.00000 (100%) |
| **Rata-rata** | — | — | — | **0.977778 (97.78%)** | **0.977553 (97.76%)** |

Keterangan:
- `Epoch AE saat berhenti` adalah jumlah epoch yang telah dijalankan sampai kondisi *early stopping* terpenuhi.
- `Train loss yang tercetak` adalah train loss pada epoch terakhir yang tercetak di terminal.
- `Best validation reconstruction loss` adalah validation loss terbaik yang digunakan untuk memilih bobot Autoencoder.
- Validation accuracy dan macro-F1 berasal dari evaluasi prediksi validasi.
- Rata-rata dihitung dari tiga nilai metrik validasi pada seed 1, 2, dan 3.
- Hasil di atas merupakan hasil validasi, bukan hasil evaluasi data uji.

## 8. Ablation study dan pencarian hyperparameter

Ablation study untuk membandingkan AE tanpa dropout dan AE dengan dropout **belum dilaksanakan** pada tiga eksperimen yang dilaporkan di atas. Implementasi saat ini tidak menggunakan dropout. Oleh karena itu, belum dapat disimpulkan pengaruh dropout berdasarkan hasil tersebut.

Pencarian hyperparameter sistematis juga belum dilakukan. Ketiga eksperimen menggunakan konfigurasi tetap yang tercantum pada Bagian 6. Ablation study dan pencarian hyperparameter hanya perlu dilaporkan sebagai hasil apabila eksperimennya benar-benar telah dijalankan.

## 9. Cara menjalankan dan keluaran program

Eksperimen validasi untuk setiap seed dijalankan dengan perintah:

```bash
python models/123450061/run.py --seed 1
python models/123450061/run.py --seed 2
python models/123450061/run.py --seed 3
```

Evaluasi data uji hanya dijalankan pada tahap akhir, setelah diizinkan oleh alur evaluasi tim:

```bash
python models/123450061/run.py --seed 1 --final
```

Program menyimpan prediksi validasi pada `results/123450061/pred_val.npy` dan memanggil `src.common.evaluate` untuk mencatat metrik. Jika argumen `--final` digunakan, program juga menghasilkan prediksi uji pada `results/123450061/pred_test.npy`.

## 10. Kesimpulan sementara

Berdasarkan tiga eksperimen, Autoencoder berhasil dilatih dan menghasilkan prediksi validasi. Validation accuracy yang diperoleh adalah 93.33% pada seed 1 serta 100% pada seed 2 dan 3, dengan rata-rata 97.78%. Rata-rata validation macro-F1 adalah 97.76%.

Pemeriksaan dimensi menunjukkan bahwa fitur Log-Mel `(64, 101)` diratakan menjadi 6464 fitur, dikodekan menjadi representasi laten 128 dimensi, dan direkonstruksi kembali menjadi 6464 fitur. Classifier menerima representasi laten tersebut dan menghasilkan tiga skor kelas. Hasil yang dilaporkan pada catatan ini terbatas pada eksperimen validasi; evaluasi data uji belum diklaim selesai.
