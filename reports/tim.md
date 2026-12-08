# Laporan Tim — Tim 27 (Taksiran Jarak Penutur dari Suara)

Laporan akhir Sprint 2 (Status **L3**). Seluruh angka komparasi ditarik dari
`results/*/metrics.json` dan `reports/hasil_komparasi.md` lewat `python run_all.py --seeds 1 2 3`.
Fakta eksperimen dipisahkan secara tegas dari interpretasi dan dugaan.

---

## Ringkasan
- **Kasus:** Klasifikasi jarak penutur (3 kelas: `1 m`, `2 m`, `3 m`) dari rekaman suara mikrofon meja (`t27-jarak-penutur.yaml`, 225 kondisi, 5 partisipan).
- **Pertanyaan yang dijawab:** Apakah rekaman audio meja sesi 18 Nov 2026 cukup memuat sinyal pembeda jarak penutur (baik dari tingkat kekerasan suara maupun ciri warna ruang) pada pemisahan lintas partisipan?
- **Temuan utama:** Pada data primer Sprint 1 yang dipakai apa adanya (Status **L3**), tidak ada jalur yang mampu memprediksi jarak secara meyakinkan (`val_macro_f1` 3 seed berkisar `0,2252–0,4228`, dekat tebakan acak `0,3333`). Diagnostik membuktikan bahwa sinyal jarak hilang karena level dBFS antar-jarak hampir datar, 73,3% puncak energi berada di luar jendela protokol `1,0–2,0 s`, dan 56,6%–82,6% sampel partisipan validasi `P04` bernilai hening/nol.

---

## Protokol
- **Mengapa Sprint 1 gagal / belum menjawab kasus (fakta terukur dari `src.protokol.mutu` dan `data/CATATAN-SESI.md`):**
  1. **Kekerasan suara hampir datar antar jarak:** pada jendela protokol `1,0–2,0 s` seluruh 225 kondisi, rerata RMS hanya `−100,62 dB` (`1 m`), `−96,32 dB` (`2 m`), dan `−104,38 dB` (`3 m`), dengan `97,3%–100%` kondisi berlevel lemah (`< −55 dB`). Pada 67 kondisi berucapan jelas di Sprint 1, selisih level `1 m → 3 m` hanya `−1,0 dB` (`−61,4 / −61,5 / −62,4 dB`), jauh dari penurunan teoretis ~`9,5 dB` (hukum kuadrat terbalik). *Dugaan:* fitur Automatic Gain Control (AGC) dan peredam bising peramban aktif saat perekaman web (status AGC tidak tercatat eksplisit pada `rekam-web.json` maupun `label.csv`).
  2. **Porsi sampel nol tinggi & tidak seimbang di validasi (`P04`):** rasio sampel hening/nol (`|x| < 1e-4`) pada `P04` mencapai **82,6%** (`1 m`), **79,8%** (`2 m`), dan **56,6%** (`3 m`), sementara 10/225 kondisi memiliki cakupan `< 100%` karena melewati celah antar-potongan audio.
  3. **Ucapan di luar jendela & keterbatasan split/blok:** 73,3% kondisi memiliki puncak energi di luar jendela `1,0–2,0 s` (rerata `1,01 s`, median `0,86 s` dalam klip `2,5 s`), dan setiap blok (`1–15`) berisi tepat satu kelas jarak sehingga split acak per ucapan berisiko membocorkan sidik blok.
- **Pemisahan data & reprodusibilitas:**
  - Split per partisipan (*participant-wise*, 0 irisan diperiksa `assert` dan `src/protokol/test_protokol.py`): Latih `P01–P03` (135 kondisi), Validasi `P04` (45 kondisi, 1 penutur), Uji `P05` (45 kondisi).
  - `data_hash`: `ffebe59be53b2e127336c283cfbfa3ce` (mode `asli`, Sprint 1 dan Sprint 2 seragam), `PYTHONHASHSEED=0`, anggaran komputasi ≤ 20 menit CPU laptop per run.
- **Metrik evaluasi:** `val_macro_f1` (utama), `val_acc`, F1 per kelas jarak (`1 m`, `2 m`, `3 m`), dan galat rata-rata (m).
- **Aturan seed & data uji (Status L3):**
  - *Grid search* hyperparameter dilarang; fokus pada diagnostik dan ≥ 2 ablation per jalur.
  - 3 seed dijalankan hanya pada jalur yang diuji tim/di atas acak (`baseline`, `tl`, `cnn`, `ae`, `trf` diuji 3 seed pada `run_all.py --seeds 1 2 3`); data uji `P05` (`--final`) **tidak dievaluasi** (`n_test = 0`).

---

## Hasil

### 1. Tabel Komparasi Tiga Seed (`python run_all.py --seeds 1 2 3`)
Sumber: [hasil_komparasi.md](hasil_komparasi.md) (`data_hash: ffebe59be53b2e127336c283cfbfa3ce`, perangkat: `cpu laptop`, `n_test = 0`).

| NIM | Jalur / Model | Parameter | `val_acc` (rerata ± sb) | `val_macro_f1` (rerata ± sb) | Durasi rerata (s) |
|---|---|---:|---:|---:|---:|
| `baseline` | MFCC + RF/SVM (pembanding non-DL) | — | `0.2444 ± 0.0222` | `0.2252 ± 0.0130` | `0.6` |
| `123450008` | Transfer Learning (`tl`, ResNet-18) | 11.171.779 *(10.498.243 dilatih)* | `0.3037 ± 0.0463` | `0.2503 ± 0.0586` | `22.3` |
| `123450036` | CNN 2D (`cnn`, `SpektrogramCNN`) | 89.315 | `0.4000 ± 0.0588` | `0.3546 ± 0.0405` | `6.0` |
| `123450061` | Autoencoder + Linear (`ae`) | 6.758.211 | `0.4444 ± 0.0385` | `0.4228 ± 0.0507` | `16.4` |
| `123450065` | Transformer + CMVN (`trf`) | 77.891 | `0.4074 ± 0.0128` | `0.3715 ± 0.0473` | `8.5` |

*Catatan non-DL tambahan (`123450036`):* eksperimen `RandomForestClassifier` dengan fitur ruang (`non_dl_ruang`, di luar `pembanding_non_dl.py` bawaan `run_all.py`) mencatat `val_macro_f1 = 0.2806 ± 0.0172` (seed 1/2/3: `0.2792 / 0.2985 / 0.2642`).

### 2. F1 per Jarak dan Galat Rata-rata pada Validasi (`P04`, `seed 3` di `results/*/pred_val.npy`)
| NIM | Model | F1 `1 m` | F1 `2 m` | F1 `3 m` | `val_macro_f1` (seed 3) | Galat rata-rata (m) | Analisis kesalahan dominan |
|---|---|---:|---:|---:|---:|---:|---|
| `baseline` | `MFCC + RF/SVM` | 0.0870 | 0.2727 | 0.3556 | 0.2384 | 1.1111 | Kelas `1 m` hampir gagal dikenali |
| `123450008` | `tl` | 0.0909 | 0.2000 | 0.4167 | 0.2359 | 1.0667 | `1 m` & `2 m` tertukar akibat 80% sampel nol `P04` |
| `123450036` | `cnn` | 0.4737 | 0.1250 | 0.5556 | 0.3847 | 0.8000 | Kelas `2 m` sangat lemah (`prediksi [23, 1, 21]`) |
| `123450061` | `ae` | 0.3478 | 0.5000 | 0.5185 | 0.4554 | 0.6222 | Cenderung menebak kelas tengah/tertentu; `1 m` lemah |
| `123450065` | `trf` | 0.1176 | 0.3158 | 0.5185 | 0.3173 | 0.9111 | Kelas `1 m` sangat rendah (`F1 0.1176`) |

### 3. Ringkasan Ablation Tiap Jalur (`seed = 1`)
- **Non-DL (`123450036`):** `Base-0` statistik spektral dasar `0.2825` vs `Base-1` + fitur ruang `0.2792` (galat `1.1111 m`). Penambahan fitur ruang tidak mengangkat model pohon di atas acak.
- **TL (`123450008`):** `L0` energi saja `0.3120`, `L1/B1` ResNet-18 freeze L1-L2 `0.2507`, `T1` scratch `0.2436`, `T2` linear probe (freeze semua backbone) `0.3902`, `B0` validasi acak `0.2059`. Membekukan seluruh *backbone* lebih stabil (`0.3902`), namun tetap di sekitar acak.
- **CNN (`123450036`):** `L0` energi saja `0.2677` (galat `1.0667 m`), `L1/F0` Log-mel penuh `0.4004` (`0.8000 m`), `F1` Log-mel + fitur ruang `0.3727` (`0.7333 m`). Level energi saja gagal membedakan jarak.
- **AE (`123450061`):** `L0` dBFS `0.2123`, `L1` MFCC+AE `0.2325`, `F0` MFCC+AE `0.2325`, `F1` MFCC + 6 proksi ruang + AE `0.3145` (prediksi `ruang_F1_AE` berat ke `2 m`: 34/45 sampel). Fitur ruang menaikkan F1 dari `0.2325` ke `0.3145` tetapi masih di bawah acak `0.3333`.
- **Transformer (`123450065`):**
  1. *Bukti AGC:* `L0_dbfs_logreg` `0.2123`, `L0_dbfs_rf` `0.1856`, `L1_mfcc_logreg` `0.2112`, `L1_trf_logmel` `0.2746`.
  2. *Fitur ruang tanpa level:* `F0_trf_logmel` `0.2746` vs `F0_trf_cmvn` `0.4044` (3 seed: `0.3715 ± 0.0473`), `F1_trf_ruang_saja` `0.3949`, `F1_trf_cmvn_ruang` `0.1911`.
  3. *Acak vs lintas blok/penutur:* `B0_acak_ucapan` `0.2037`, `B1_lintas_blok` `0.2191`, `B1_lintas_penutur` `0.2746`, `Kontrol_label_acak` `0.3032`.

---

## Analisis
1. **AGC vs petunjuk level (`dBFS`):**
   - *Fakta:* seluruh uji fitur level saja (`L0` di TL `0.3120`, CNN `0.2677`, AE `0.2123`, Transformer `0.1856–0.2123`) berada di bawah atau tepat di tebakan acak (`0.3333`). Pada sampel non-hening (`<50%` nol) `P01–P04`, rerata RMS berkisar `−67.42 ± 2.67 dBFS` (`1 m`), `−67.23 ± 2.30 dBFS` (`2 m`), dan `−66.64 ± 4.46 dBFS` (`3 m`).
   - *Dugaan:* fitur AGC dan peredam bising peramban meratakan amplitudo jarak jauh dan memangkas ucapan pelan menjadi sampel nol, sehingga petunjuk fisika jarak yang paling kuat hilang sebelum masuk ke model.
2. **Fitur ruang (proksi DRR & rasio energi) tanpa petunjuk level:**
   - *Fakta:* pada Transformer, menghilangkan level global per ucapan (`CMVN`) menaikkan `val_macro_f1` dari `0.2918` menjadi `0.3715 ± 0.0473` (konsisten di ketiga seed); pada AE, proksi fitur ruang menaikkan `F0 → F1` (`0.2325 → 0.3145`), sedangkan pada non-DL (`0.2825 → 0.2792`) dan CNN (`0.4004 → 0.3727`) tidak menaikkan F1-makro.
   - *Interpretasi:* warna spektrum dan proksi gema memberi sedikit sinyal relatif ketika bias level dihilangkan, namun pada ukuran latih 135 kondisi dan dominasi sampel nol di `P04`, sinyal itu belum cukup kuat atau stabil untuk dipakai mengklasifikasikan jarak.
3. **Keterbatasan data kecil & validasi lintas penutur/blok:**
   - *Fakta:* pada uji kontrol Transformer, melatih dengan label acak (`0.3032`) menghasilkan skor setara dengan protokol resmi Sprint 1 (`0.2746`). Validasi `P04` hanya berisi 1 penutur yang 79,8%–82,6% sampelnya nol pada `1 m` dan `2 m`, sehingga model cenderung menghasilkan logit identik pada sampel hening dan memprediksi satu kelas dominan.
   - *Batas berlaku:* angka komparasi (`0.4228 ± 0.0507` pada AE atau `0.3715 ± 0.0473` pada Transformer) **tidak boleh** dipakai mengklaim model siap pakai ataupun memilih arsitektur terbaik secara umum sebelum data direkam ulang tanpa AGC.

---

## Rekomendasi
- **Purwarupa B-min (Status L3 — `models/123450061/diagnostik.py` & `diagnostik.md`):**
  - **Status:** **BELUM LAYAK UNTUK INFERENSI OPERASIONAL.** Tim memilih jalur **skrip diagnostik** (opsi resmi kelonggaran Status L3) berdasarkan AE (`val_macro_f1` 3 seed `0.4228 ± 0.0507`), yang menelaah keempat varian artefak `results/123450061/sprint2/` serta keterbatasannya secara jujur.
  - **Ukuran & waktu ukur:** gabungan berkas diagnostik (`metrics.json` + `pred_val.npy`) berukuran `750–773 byte` (~`0.75 KB` di Linux; `764–787 byte` di catatan Windows) dengan waktu baca artefak `0.28–1.74 ms` di CPU Linux (`28.15–44.62 ms` di catatan Windows). *Catatan:* ini adalah ukuran dan waktu baca artefak diagnostik, bukan ukuran bobot model ekspor maupun latensi inferensi audio baru (bobot AE/classifier/scaler belum diekspor).
  - **Alasan:** semua model masih dekat tebakan acak akibat AGC dan sampel nol `P04`, dan bahkan varian terbaik ablation AE (`ruang_F1_AE`) menebak `2 m` pada `34/45` kondisi (`F1 1 m = 0.26`, `3 m = 0.11`). Mengekspor model ke produksi hanya akan menyesatkan pengguna.
- **Syarat wajib sebelum uji data uji (`--final` / `P05`):**
  1. Perekaman ulang dengan AGC, *noise suppression*, dan *echo cancellation* peramban dimatikan secara eksplisit serta dicatat di metadata sesi.
  2. Penyelarasan jendela ke ucapan aktif (mis. mode `pusat`/`geser` di `pemotong_primer.py`) dan verifikasi penurunan dBFS antar-jarak (`1 m → 3 m`) melalui `src.protokol.mutu` sebelum pelatihan ulang.

---

## Pembagian Kerja

| Anggota | NIM | Jalur | Ablation / Artefak Utama Sprint 2 | Bagian Laporan yang Ditulis |
|---|---|---|---|---|
| Nabyla Sharfina | `123450008` | TL (`tl`) & Penjaga Data | `src.protokol.mutu`, `test_protokol.py`, `PROTOKOL.md` Sprint 2, 5 varian ablation TL (`L0`, `L1/B1`, `T1`, `T2`, `B0`) | Protokol, diagnostik mutu data, catatan TL |
| Rosalia Siregar | `123450036` | CNN (`cnn`) & Non-DL | Ablation CNN (`L0`, `L1/F0`, `F1`) dan ablation non-DL (`Base-0`, `Base-1` fitur ruang) 3 seed | Hasil & analisis CNN serta pembanding non-DL |
| Erma Daniar Safitri | `123450061` | AE (`ae`) & Purwarupa B-min | 4 varian ablation AE (`agc_L0`, `agc_L1`, `ruang_F0`, `ruang_F1`), confusion matrix, Purwarupa Diagnostik B-min | Catatan AE, diagnostik prediksi, Rekomendasi B-min |
| Giofani Aristyo | `123450065` | Transformer (`trf`) & Integrator | 3 ablation Transformer (`agc`, `ruang`, `blok`) + CMVN 3 seed, perbaikan `run_all.py` & `analisis.py`, integrasi komparasi & Portofolio | Ringkasan, penyusunan Protokol, Hasil komparasi, Analisis gabungan, finalisasi `reports/tim.md` & `README.md` |
