# Purwarupa Diagnostik AE – Sprint 2

## 1. Tujuan

Purwarupa ini digunakan untuk menunjukkan hasil evaluasi dan keterbatasan model Autoencoder (AE) pada eksperimen Sprint 2. Purwarupa berfungsi sebagai alat diagnostik untuk membaca hasil eksperimen yang telah tersimpan, bukan sebagai sistem prediksi audio baru dan belum ditujukan untuk penggunaan operasional.

## 2. Cara Menjalankan

Jalankan perintah berikut dari direktori utama repository:

```powershell
.\.venv\Scripts\python.exe models\123450061\diagnostik.py
```

Skrip membaca artefak `metrics.json` dan `pred_val.npy` dari empat variasi eksperimen Sprint 2. Skrip menampilkan metrik evaluasi, jumlah prediksi, distribusi kelas prediksi, ukuran artefak, dan waktu pembacaan file.

## 3. Hasil Komparasi dan Diagnostik

Berdasarkan hasil komparasi tiga seed pada `reports/hasil_komparasi.md`, model Autoencoder (AE) memperoleh rata-rata macro F1 tertinggi dibandingkan model lain.

| Model | Validation Accuracy | Validation Macro F1 | Durasi |
|---|---:|---:|---:|
| Baseline MFCC + RF/SVM | 0,2444 ± 0,0222 | 0,2252 ± 0,0130 | 0,6 detik |
| TL | 0,3037 ± 0,0463 | 0,2503 ± 0,0586 | 22,3 detik |
| CNN | 0,4000 ± 0,0588 | 0,3546 ± 0,0405 | 6,0 detik |
| AE | 0,4444 ± 0,0385 | 0,4228 ± 0,0507 | 16,4 detik |
| Transformer | 0,4074 ± 0,0128 | 0,3715 ± 0,0473 | 8,5 detik |

Hasil tersebut menunjukkan bahwa AE memiliki rata-rata macro F1 tertinggi pada komparasi Sprint 2. Namun, hasil ini belum cukup untuk menyatakan model siap digunakan secara operasional.

### 3.1 Hasil Empat Variasi Eksperimen

Berikut hasil diagnostik empat variasi eksperimen AE yang tersimpan pada direktori `results/123450061/sprint2/`.

| Varian | Accuracy | Macro F1 | Jumlah Prediksi |
|---|---:|---:|---:|
| agc_L0_dbfs | 0,266667 | 0,212251 | 45 |
| agc_L1_mfcc_AE | 0,244444 | 0,232482 | 45 |
| ruang_F0_AE | 0,244444 | 0,232482 | 45 |
| ruang_F1_AE | 0,400000 | 0,314470 | 45 |

Di antara empat variasi tersebut, `ruang_F1_AE` memperoleh hasil terbaik dengan macro F1 sebesar 0,314470. Nilai ini merupakan hasil eksperimen variasi, bukan nilai rata-rata tiga seed pada tabel komparasi model.

## 4. Hasil Model Final AE

Berdasarkan `results/123450061/metrics.json`, hasil model AE pada seed 3 adalah sebagai berikut.

| Metrik | Hasil |
|---|---:|
| Validation Accuracy | 0,466667 |
| Validation Macro F1 | 0,455448 |
| Jumlah data validasi | 45 |
| Jumlah data test | 0 |
| Seed | 3 |
| Perangkat | CPU laptop |
| Durasi eksperimen | 18,2 detik |

Nilai tersebut merupakan hasil satu seed, sehingga tidak boleh disamakan dengan rata-rata tiga seed pada tabel komparasi Sprint 2.

## 5. Distribusi Prediksi

Berdasarkan hasil diagnostik variasi `ruang_F1_AE`, distribusi prediksi pada data validasi adalah sebagai berikut.

| Kelas Prediksi | Jumlah |
|---|---:|
| 1 meter | 8 |
| 2 meter | 34 |
| 3 meter | 3 |
| **Total** | **45** |

Distribusi tersebut menunjukkan kecenderungan prediksi pada kelas 2 meter. Hal ini menjadi salah satu catatan keterbatasan model dalam membedakan kelas jarak.

## 6. Contoh Prediksi Data Validasi

Berikut lima contoh prediksi model AE seed 3 yang diambil dari data validasi partisipan P04.

| Kondisi | Jarak Aktual | Prediksi | Hasil |
|---|---|---|---|
| 136 | 1 m | 3 m | Salah |
| 137 | 1 m | 2 m | Salah |
| 166 | 2 m | 2 m | Benar |
| 181 | 3 m | 2 m | Salah |
| 182 | 3 m | 2 m | Salah |

Contoh tersebut memperlihatkan bahwa model masih mengalami kesalahan klasifikasi, terutama pada sampel jarak 1 meter dan 3 meter. Tabel ini hanya merupakan contoh sebagian prediksi, bukan keseluruhan hasil evaluasi.

## 7. Ukuran Artefak dan Waktu Baca

Pengukuran dilakukan terhadap gabungan ukuran file `metrics.json` dan `pred_val.npy` pada setiap variasi eksperimen. Waktu yang dicatat merupakan waktu pembacaan kedua file tersebut.

| Varian | Ukuran Artefak | Waktu Baca |
|---|---:|---:|
| agc_L0_dbfs | 787 byte | 37,868 ms |
| agc_L1_mfcc_AE | 773 byte | 37,177 ms |
| ruang_F0_AE | 770 byte | 28,146 ms |
| ruang_F1_AE | 764 byte | 44,624 ms |

**Catatan:** Ukuran tersebut bukan ukuran model AE terlatih. Waktu yang diukur juga bukan latensi inferensi CPU, melainkan waktu pembacaan file artefak diagnostik. Latensi inferensi untuk satu contoh belum dapat diukur karena model belum tersedia dalam bentuk artefak siap inferensi.

## 8. Status AGC

Status AGC tidak tercatat secara eksplisit dalam metadata `label.csv`. Pengaruh AGC hanya dapat diperiksa secara tidak langsung melalui analisis karakteristik energi audio atau tingkat dBFS terhadap jarak.

Oleh karena itu, status AGC belum dapat dipastikan dan tidak dinyatakan aktif maupun nonaktif.

## 9. Keterbatasan

Beberapa keterbatasan yang ditemukan pada purwarupa ini adalah:

1. Bobot Autoencoder, classifier, dan scaler belum disimpan sebagai artefak model siap inferensi.
2. Skrip diagnostik hanya membaca hasil prediksi validasi yang telah tersimpan dan tidak menerima audio baru.
3. Evaluasi menggunakan 45 sampel validasi dari partisipan P04.
4. Distribusi prediksi pada variasi `ruang_F1_AE` menunjukkan kecenderungan pada kelas 2 meter.
5. Hasil validasi belum membuktikan kemampuan generalisasi model terhadap partisipan lain.
6. Latensi inferensi CPU untuk satu contoh belum dapat diukur karena belum tersedia model siap inferensi.
7. Status AGC belum dapat dipastikan berdasarkan metadata yang tersedia.

## 10. Kesimpulan dan Disclaimer

Model AE memperoleh rata-rata macro F1 tertinggi sebesar 0,4228 ± 0,0507 pada komparasi tiga seed Sprint 2. Meskipun demikian, hasil evaluasi masih terbatas pada partisipan P04 dan belum membuktikan kemampuan generalisasi terhadap partisipan lain.

Selain itu, bobot model, classifier, dan scaler belum tersedia sebagai artefak inferensi siap pakai. Dengan demikian, purwarupa B-min menggunakan jalur diagnostik untuk menunjukkan hasil eksperimen dan keterbatasan model, bukan sebagai sistem inferensi audio baru.

**Status: BELUM LAYAK UNTUK INFERENSI OPERASIONAL.**

**Disclaimer:** Hasil purwarupa hanya digunakan untuk demonstrasi diagnostik dan evaluasi penelitian. Prediksi yang ditampilkan tidak boleh digunakan sebagai acuan pengukuran jarak yang sebenarnya.