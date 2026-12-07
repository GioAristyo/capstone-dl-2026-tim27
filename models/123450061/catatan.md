# Catatan Model — 123450061

## 1. Tujuan dan alur model

Model utama yang dikembangkan adalah **Autoencoder (AE)** untuk mempelajari representasi laten dari fitur Log-Mel Spectrogram. Representasi laten tersebut kemudian digunakan sebagai masukan bagi *linear classifier* untuk mengklasifikasikan jarak menjadi tiga kelas.

Pada Sprint 1, fitur Log-Mel berukuran `(64, 101)` diratakan (*flatten*) menjadi 6464 fitur sebelum masuk ke Autoencoder.

Pada Sprint 2, dilakukan eksperimen ablation untuk mendiagnosis pengaruh fitur dBFS, MFCC, dan fitur proksi ruang terhadap performa klasifikasi.

## 2. Pembagian data

Pembagian data mengikuti protokol tim:

| Bagian data | Partisipan | Jumlah sampel |
|---|---|---:|
| Latih | P01, P02, P03 | 135 |
| Validasi | P04 | 45 |
| Uji | P05 | 45 |

Khusus eksperimen Sprint 2, loader hanya memuat data P01–P04. Data P05 tidak dimuat maupun digunakan dalam eksperimen.

Bentuk fitur Log-Mel pada Sprint 1:

| Bagian data | Bentuk fitur | Bentuk label |
|---|---|---|
| Latih | `(135, 64, 101)` | `(135,)` |
| Validasi | `(45, 64, 101)` | `(45,)` |

## 3. Arsitektur Autoencoder Sprint 1

| Komponen | Konfigurasi |
|---|---|
| Dimensi input | 6464 |
| Encoder | Linear(6464, 512) + ReLU + Linear(512, 128) |
| Dimensi laten | 128 |
| Decoder | Linear(128, 512) + ReLU + Linear(512, 6464) |
| Reconstruction loss | Mean Squared Error |
| Classifier | Linear(128, 3) |
| Loss classifier | Cross Entropy Loss |

## 4. Optimizer dan regularisasi

Konfigurasi Autoencoder Sprint 1:

| Bagian | Optimizer | Learning rate | Weight decay |
|---|---|---:|---:|
| Autoencoder | Adam | 0.001 | 0.00001 |
| Classifier | Adam | 0.001 | 0.0001 |

Konfigurasi pelatihan:

| Parameter | Nilai |
|---|---:|
| Batch size | 16 |
| Maksimum epoch AE | 100 |
| Patience AE | 15 |
| Maksimum epoch classifier | 200 |
| Patience classifier | 20 |
| Perangkat | CPU |
| Regularisasi | Weight decay |
| Dropout | Tidak digunakan |

Pemilihan bobot Autoencoder menggunakan validation reconstruction loss terendah. Pemilihan bobot classifier menggunakan validation accuracy tertinggi.

## 5. Hasil resmi Sprint 1

Hasil resmi eksperimen AE Sprint 1:

| Model | Seed | Accuracy validasi | Macro F1 validasi |
|---|---:|---:|---:|
| Autoencoder | 1 | 0.466667 | 0.448585 |

Informasi eksperimen:

- Data hash: `ffebe59be53b2e127336c283cfbfa3ce`
- Perangkat: CPU laptop
- Jumlah data validasi: 45
- Jumlah data uji yang dievaluasi: 0

Hasil ini digunakan sebagai pembanding untuk eksperimen Sprint 2.

## 6. Tujuan ablation Sprint 2

Sprint 2 difokuskan pada diagnosis kualitas data dan pengaruh representasi fitur, bukan pencarian hyperparameter secara sistematis.

Dua kelompok eksperimen dilakukan:

1. **Ablation AGC:** membandingkan fitur dBFS dengan fitur MFCC.
2. **Ablation fitur ruang:** membandingkan MFCC saja dengan gabungan MFCC dan enam fitur proksi ruang.

Seluruh eksperimen menggunakan seed 1 dan pembagian data resmi P01–P03 untuk training serta P04 untuk validasi.

## 7. Konfigurasi eksperimen ablation

### 7.1 Ablation AGC

| Varian | Fitur | Model |
|---|---|---|
| L0 | RMS dBFS dan peak dBFS | Logistic Regression |
| L1 | MFCC mean dan standard deviation (26 fitur) | Autoencoder + linear classifier |

Fitur L0 digunakan untuk menguji apakah informasi tingkat amplitudo masih cukup membedakan jarak. L1 menggunakan representasi MFCC sebagai pembanding.

### 7.2 Ablation fitur ruang

| Varian | Fitur | Model |
|---|---|---|
| F0 | MFCC mean dan standard deviation (26 fitur) | Autoencoder + linear classifier |
| F1 | MFCC (26 fitur) + enam proksi ruang (12 fitur) | Autoencoder + linear classifier |

Enam proksi fitur ruang yang digunakan:

1. Rasio energi awal dan akhir.
2. Rasio modulasi envelope.
3. Kemiringan peluruhan energi (*decay slope proxy*).
4. Rasio energi mel frekuensi tinggi dan rendah.
5. Spectral flatness.
6. Envelope flux.

Fitur-fitur tersebut merupakan proksi karakteristik akustik ruang dan gema, bukan pengukuran langsung DRR atau RT60.

Dimensi fitur:

| Varian | Dimensi |
|---|---:|
| L0 | 2 |
| L1 | 26 |
| F0 | 26 |
| F1 | 38 |

Standardisasi fitur dilakukan menggunakan parameter StandardScaler yang dipelajari dari data latih saja.

### 7.3 Konfigurasi Autoencoder Sprint 2

| Parameter | Nilai |
|---|---:|
| Optimizer | Adam |
| Learning rate AE | 0.001 |
| Weight decay AE | 0.00001 |
| Reconstruction loss | MSE |
| Batch size | 16 |
| Maksimum epoch AE | 100 |
| Patience AE | 15 |
| Optimizer classifier | Adam |
| Learning rate classifier | 0.001 |
| Weight decay classifier | 0.0001 |
| Loss classifier | Cross Entropy |
| Maksimum epoch classifier | 200 |
| Patience classifier | 20 |
| Perangkat | CPU |
| Seed | 1 |

## 8. Hasil eksperimen Sprint 2

Hasil eksperimen berdasarkan `metrics.json`:

| Varian | Accuracy | Macro F1 | Durasi |
|---|---:|---:|---:|
| L0 – dBFS | 0.266667 | 0.212251 | 0.027 detik |
| L1 – MFCC + AE | 0.244444 | 0.232482 | 8.053 detik |
| F0 – MFCC + AE | 0.244444 | 0.232482 | 1.928 detik |
| F1 – MFCC + proksi ruang + AE | **0.400000** | **0.314470** | 6.439 detik |

Informasi seluruh eksperimen:

- Seed: 1
- Data hash: `ffebe59be53b2e127336c283cfbfa3ce`
- Data latih: 135 sampel
- Data validasi: 45 sampel
- Data uji: tidak dimuat dan tidak dievaluasi
- Perangkat: CPU laptop

### 8.1 Analisis hasil ablation AGC

L0 memperoleh Accuracy 0.266667 dan Macro F1 0.212251. Sementara itu, L1 memperoleh Accuracy 0.244444 dan Macro F1 0.232482.

Hasil tersebut menunjukkan bahwa fitur RMS dan peak dBFS saja belum memberikan performa klasifikasi yang baik. MFCC menghasilkan Macro F1 sedikit lebih tinggi, tetapi Accuracy masih rendah.

### 8.2 Analisis hasil ablation fitur ruang

F0 memperoleh Accuracy 0.244444 dan Macro F1 0.232482. Setelah ditambahkan enam fitur proksi ruang pada F1, Accuracy meningkat menjadi 0.400000 dan Macro F1 meningkat menjadi 0.314470.

Dengan demikian, pada eksperimen ini penambahan fitur proksi ruang memberikan peningkatan performa dibandingkan penggunaan MFCC saja.

Peningkatan tersebut menunjukkan bahwa informasi tambahan dari karakteristik akustik ruang berpotensi membantu klasifikasi jarak. Namun, hasil ini masih bersifat indikatif karena hanya menggunakan satu seed dan satu partisipan validasi.

### 8.3 Perbandingan Sprint 1 dan Sprint 2

| Eksperimen | Accuracy | Macro F1 |
|---|---:|---:|
| AE Sprint 1 | 0.466667 | 0.448585 |
| F1 Sprint 2 | 0.400000 | 0.314470 |

Walaupun F1 merupakan varian terbaik dalam ablation Sprint 2, performanya belum melampaui hasil AE Sprint 1.

Hasil tersebut belum dapat digunakan untuk menyimpulkan bahwa penambahan fitur ruang meningkatkan performa model utama secara keseluruhan.

### 8.4 Diagnostik hasil prediksi F1

Diagnostik dilakukan terhadap 45 sampel validasi dari partisipan P04 menggunakan prediksi yang tersimpan pada `ruang_F1_AE/pred_val.npy`.

**Distribusi prediksi:**

| Kelas jarak | Jumlah prediksi |
|---|---:|
| 1 m | 8 |
| 2 m | 34 |
| 3 m | 3 |
| **Total** | **45** |

**Confusion matrix:**

Baris menunjukkan kelas aktual dan kolom menunjukkan kelas prediksi.

| Aktual / Prediksi | 1 m | 2 m | 3 m |
|---|---:|---:|---:|
| 1 m | 3 | 11 | 1 |
| 2 m | 0 | 14 | 1 |
| 3 m | 5 | 9 | 1 |

**Classification report:**

| Kelas | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 1 m | 0.38 | 0.20 | 0.26 | 15 |
| 2 m | 0.41 | 0.93 | 0.57 | 15 |
| 3 m | 0.33 | 0.07 | 0.11 | 15 |
| Macro average | 0.37 | 0.40 | 0.31 | 45 |

Hasil diagnostik menunjukkan bahwa model memiliki kecenderungan memprediksi kelas 2 m, yaitu sebanyak 34 dari 45 sampel. Recall kelas 2 m mencapai 0.93, sedangkan recall kelas 1 m dan 3 m masing-masing hanya 0.20 dan 0.07.

Dengan demikian, meskipun model memperoleh Accuracy 0.40, kemampuan klasifikasi antarjarak belum seimbang. Model masih kesulitan membedakan kelas 1 m dan 3 m.

### 8.5 Pertimbangan jumlah seed

Berdasarkan ketentuan Sprint 2 Status L3 dalam `src/protokol/PROTOKOL.md`, penggunaan tiga seed diprioritaskan apabila performa berada di atas tingkat tebakan acak. Apabila hasil berada di sekitar tingkat tebakan acak (±0.33), satu seed disertai diagnostik dapat digunakan.

Macro F1 varian F1 sebesar 0.314470 berada di sekitar baseline acak 0.333. Oleh karena itu, eksperimen ini menggunakan satu seed dengan diagnostik kualitas data dan analisis hasil prediksi sebagai dasar interpretasi.

Keputusan tersebut tidak berarti performa model telah terbukti setara dengan tebakan acak secara statistik. Evaluasi masih terbatas pada satu seed dan satu partisipan validasi, yaitu P04.

## 9. Keterbatasan eksperimen

Beberapa keterbatasan yang ditemukan:

1. Eksperimen hanya menggunakan satu seed.
2. Data validasi hanya berasal dari partisipan P04.
3. Jumlah data validasi relatif terbatas, yaitu 45 sampel.
4. Fitur ruang yang digunakan merupakan proksi, bukan pengukuran langsung parameter akustik ruang.
5. Pemilihan checkpoint classifier menggunakan validation accuracy sehingga data validasi juga berperan dalam pemilihan model.
6. Hasil ablation belum membuktikan generalisasi pada partisipan lain.

Eksperimen Sprint 2 difokuskan pada diagnosis data dan perbandingan representasi fitur, bukan pencarian hyperparameter.

## 10. Lokasi keluaran eksperimen

Setiap varian menyimpan dua file:

- `metrics.json`: informasi metrik dan konfigurasi eksperimen.
- `pred_val.npy`: prediksi untuk data validasi.

Lokasi penyimpanan:

```text
results/123450061/sprint2/
├── agc_L0_dbfs/
│   ├── metrics.json
│   └── pred_val.npy
├── agc_L1_mfcc_AE/
│   ├── metrics.json
│   └── pred_val.npy
├── ruang_F0_AE/
│   ├── metrics.json
│   └── pred_val.npy
└── ruang_F1_AE/
    ├── metrics.json
    └── pred_val.npy
```

Perintah menjalankan seluruh eksperimen:

```powershell
$env:PYTHONHASHSEED="0"
python models/123450061/run_sprint2.py --seed 1 --ablation all
```

Eksperimen dijalankan tanpa argumen `--final` dan tanpa memuat data P05.

## 11. Kesimpulan

Berdasarkan hasil Sprint 2, varian F1 yang menggabungkan MFCC dengan enam fitur proksi ruang menghasilkan performa terbaik, yaitu Accuracy 0.400000 dan Macro F1 0.314470.

Hasil ini lebih baik dibandingkan F0 yang hanya menggunakan MFCC, tetapi belum melampaui hasil AE Sprint 1. Temuan tersebut menunjukkan bahwa penambahan fitur proksi ruang berpotensi memberikan informasi tambahan untuk klasifikasi jarak.

Namun, keterbatasan jumlah data validasi, penggunaan satu seed, dan karakteristik data yang masih lemah perlu dipertimbangkan dalam interpretasi hasil. Oleh karena itu, hasil Sprint 2 lebih tepat digunakan sebagai diagnosis kualitas data dan representasi fitur daripada klaim peningkatan performa model secara umum.