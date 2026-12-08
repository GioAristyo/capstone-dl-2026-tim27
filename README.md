# Taksiran Jarak Penutur dari Suara — Capstone Deep Learning Tim 27 (ITERA)

Repositori **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model** (Program Studi Sains Data ITERA, Tim 27).

---

## 1. Kasus & Pertanyaan yang Dijawab
- **Kasus:** Klasifikasi jarak penutur (3 kelas: `1 m`, `2 m`, `3 m`) dari rekaman suara mikrofon meja (`t27-jarak-penutur.yaml`).
- **Pertanyaan yang dijawab:** Apakah rekaman audio meja sesi 18 Nov 2026 memuat sinyal jarak yang cukup (baik dari kekerasan suara maupun warna ruang) untuk mengklasifikasikan jarak penutur lintas partisipan (`P01–P03` latih → `P04` validasi)?
- **Ringkasan temuan (Status L3):** Pada data primer yang dipakai apa adanya, seluruh jalur berada di sekitar tebakan acak (`val_macro_f1` 3 seed `0,2252–0,4228`; acak `0,3333`). Diagnostik membuktikan sinyal level hilang karena kekerasan suara antar-jarak hampir datar (dugaan AGC peramban), `73,3%` puncak ucapan berada di luar jendela `1,0–2,0 s`, dan `56,6%–82,6%` sampel `P04` bernilai hening/nol.

---

## 2. Data Meja & Protokol Evaluasi
- **Sesi data primer:** `sesi-20261118-082640` (label 225 kondisi, sensor, log) dan `web-20261118-082645-b400` (audio web mono 48 kHz, 24 potongan × 60 s), tanggal 18 Nov 2026. Data mentah tidak di-commit ke GitHub (lihat `data/MANIFEST.json` dan `data/CATATAN-SESI.md`).
- **Label & split beku (`seed 2026`):** `0` (`1 m`), `1` (`2 m`), `2` (`3 m`), masing-masing 75 kondisi (total 225 kondisi). Pemisahan **lintas partisipan** (*participant-wise*, 0 irisan):
  - Latih: `P01, P02, P03` (135 kondisi)
  - Validasi: `P04` (45 kondisi)
  - Uji: `P05` (45 kondisi — **tidak disentuh / tidak dievaluasi pada Sprint 2**)
- **Praproses & metrik (`src/protokol/PROTOKOL.md`):** Pemotongan mode `asli`, jendela ucapan `1,0–2,0 s` (16 kHz) → Log-mel 64 pita (`64 × 101`) terstandarisasi dari data latih saja. Metrik utama: `val_macro_f1` (rerata ± simpangan baku dari 3 seed); `data_hash`: `ffebe59be53b2e127336c283cfbfa3ce`.
- **Aturan Status L3 (Sprint 2):** Tidak ada pengambilan data ulang maupun *grid search* hyperparameter; fokus pada diagnostik mutu data (`src.protokol.mutu`) dan ≥ 2 ablation per jalur.

---

## 3. Jalur Model & Hasil Komparasi (3 Seed)
Hasil resmi dari `PYTHONHASHSEED=0 python run_all.py --seeds 1 2 3` pada `cpu laptop` (`data_hash: ffebe59be53b2e127336c283cfbfa3ce`, `n_test = 0`):

| NIM | Jalur / Model | Parameter | `val_acc` (rerata ± sb) | `val_macro_f1` (rerata ± sb) | Durasi rerata (s) |
|---|---|---:|---:|---:|---:|
| `baseline` | Pembanding non-DL (MFCC + RF/SVM) | — | `0.2444 ± 0.0222` | `0.2252 ± 0.0130` | `0.6` |
| `123450008` | Transfer Learning (`tl`, ResNet-18 1-kanal) | 11.171.779 | `0.3037 ± 0.0463` | `0.2503 ± 0.0586` | `22.3` |
| `123450036` | CNN 2D (`cnn`, `SpektrogramCNN`) | 89.315 | `0.4000 ± 0.0588` | `0.3546 ± 0.0405` | `6.0` |
| `123450061` | Autoencoder + Linear (`ae`) | 6.758.211 | `0.4444 ± 0.0385` | `0.4228 ± 0.0507` | `16.4` |
| `123450065` | Transformer Encoder + CMVN (`trf`) | 77.891 | `0.4074 ± 0.0128` | `0.3715 ± 0.0473` | `8.5` |

Rincian per seed dan tabel ablation masing-masing jalur tersedia di [reports/hasil_komparasi.md](reports/hasil_komparasi.md) serta `models/<nim>/catatan.md`.

---

## 4. Purwarupa B-min (Diagnostik Kelayakan — Status L3)
- **Jalur terpilih:** **Skrip Diagnostik AE** ([models/123450061/diagnostik.py](models/123450061/diagnostik.py) dan [models/123450061/diagnostik.md](models/123450061/diagnostik.md)) — opsi resmi kelonggaran Status L3.
- **Alasan pemilihan:** Meski `ae` mencatat `val_macro_f1` tertinggi pada komparasi 3 seed (`0.4228 ± 0.0507`), nilainya masih dekat tebakan acak, validasi hanya berasal dari 1 penutur (`P04`), dan varian ablation terbaiknya (`ruang_F1_AE`) cenderung menebak kelas `2 m` (`34/45` sampel). Karena itu tim tidak mengekspor model ke produksi dan memilih purwarupa diagnostik untuk menunjukkan batas data secara jujur (**Status: BELUM LAYAK UNTUK INFERENSI OPERASIONAL**).
- **Ukuran artefak & waktu ukur:** Gabungan berkas diagnostik (`metrics.json` + `pred_val.npy`) per varian berukuran `750–773 byte` (~`0,75 KB`) dengan waktu baca artefak `0,28–1,74 ms` di CPU Linux (`764–787 byte` dan `28,15–44,62 ms` pada pengukuran Windows). *Catatan:* bobot model terlatih belum diekspor sehingga ini adalah ukuran/waktu baca artefak diagnostik, bukan latensi inferensi audio baru.
- **Status AGC:** Tidak tercatat eksplisit di `label.csv` maupun `rekam-web.json`; diduga aktif dari datar-nya level dBFS (`−100,62 / −96,32 / −104,38 dB` untuk `1 / 2 / 3 m`).

**Contoh prediksi data validasi `P04` (AE `seed 3` dari `diagnostik.md`):**

| Kondisi | Label Aktual | Prediksi | Status | Status AGC |
|---:|---|---|---|---|
| `136` | `1 m` | `3 m` | Salah | Tidak tercatat eksplisit (diduga aktif) |
| `137` | `1 m` | `2 m` | Salah | Tidak tercatat eksplisit (diduga aktif) |
| `166` | `2 m` | `2 m` | Benar | Tidak tercatat eksplisit (diduga aktif) |
| `181` | `3 m` | `2 m` | Salah | Tidak tercatat eksplisit (diduga aktif) |
| `182` | `3 m` | `2 m` | Salah | Tidak tercatat eksplisit (diduga aktif) |

---

## 5. Batas Berlaku Data
1. Rekaman data primer diduga terkompresi oleh AGC dan peredam bising peramban sehingga hukum peluruhan level jarak (`~9,5 dB` dari `1 m` ke `3 m`) tidak muncul.
2. `73,3%` puncak energi berada di luar jendela protokol `1,0–2,0 s`, dan `P04` didominasi sampel nol (`82,6%` di `1 m`, `79,8%` di `2 m`).
3. Validasi hanya mencakup 1 penutur (`45` sampel). Hasil ini tidak berlaku untuk pengukuran jarak di dunia nyata sebelum dilakukan perekaman ulang tanpa AGC dan penyesuaian jendela ucapan aktif.

---

## 6. Anggota Tim & Tautan Laporan
- **123450008 — Nabyla Sharfina:** Transfer Learning (`tl`), Penjaga Data (`src/protokol/`)
- **123450036 — Rosalia Siregar:** CNN (`cnn`), Pembanding non-DL
- **123450061 — Erma Daniar Safitri:** Autoencoder (`ae`), Purwarupa B-min (`diagnostik.py`)
- **123450065 — Giofani Aristyo:** Transformer (`trf`), Integrator (`run_all.py`, `reports/`, Portofolio)

**Dokumen utama:**
- Laporan lengkap tim: [reports/tim.md](reports/tim.md)
- Catatan pemakaian AI tim: [AI_LOG.md](AI_LOG.md)
- Protokol & diagnostik mutu data: [src/protokol/PROTOKOL.md](src/protokol/PROTOKOL.md) dan [data/CATATAN-SESI.md](data/CATATAN-SESI.md)

---

## 7. Cara Menjalankan Ulang

### A. Siapkan lingkungan & data primer meja
Letakkan arsip sesi `tim27_sesi-20261118-082640.tar.gz` dan `tim27_web-20261118-082645-b400.tar` ke folder `data/`, lalu ekstrak:
```bash
mkdir -p data/mentah/sesi data/mentah/web
tar -xzf data/tim27_sesi-20261118-082640.tar.gz -C data/mentah/sesi --strip-components=1
tar -xf data/tim27_web-20261118-082645-b400.tar -C data/mentah/web
```

### B. Reproduksi lengkap dari nol
```bash
git clone https://github.com/GioAristyo/capstone-dl-2026-tim27.git
cd capstone-dl-2026-tim27
python3 -m venv .venv && source .venv/bin/activate   # Windows: python -m venv .venv && .venv\Scripts\activate
pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
pip install --no-cache-dir -r requirements.txt

# Bangkitkan potongan audio 16 kHz & label.csv (bila belum ada), lalu verifikasi data_hash
python -m src.protokol.data
python -c "from src.common import manifest, split; print(manifest.data_hash(f'split:{split.SEED_SPLIT}'.encode()))"
# Harus menghasilkan: ffebe59be53b2e127336c283cfbfa3ce

python -m src.protokol.mutu          # Diagnostik dBFS per jarak & kualitas rekaman
python -m pytest -q

PYTHONHASHSEED=0 python run_all.py --seeds 1 2 3
python -m src.protokol.analisis
python models/123450061/diagnostik.py
```

Lisensi: MIT.
