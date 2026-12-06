# Laporan Tim — Tim 27 (Taksiran Jarak Penutur dari Suara)

Dokumen laporan Sprint 2 (status **L3**). Seluruh angka di bagian Hasil ditarik dari
`results/*/metrics.json` dan `reports/hasil_komparasi.md` melalui `python run_all.py --seeds 1 2 3`.
Fakta eksperimen dipisahkan secara tegas dari interpretasi dan dugaan.

---

## Ringkasan
- **Kasus:** Klasifikasi jarak penutur (3 kelas: `1 m`, `2 m`, `3 m`) dari rekaman suara mikrofon meja (`t27-jarak-penutur.yaml`, 225 kondisi, 5 partisipan).
- **Status & temuan utama:** **[MENUNGGU HASIL FINAL SPRINT 2]** Pada data primer 18 Nov (dipakai apa adanya tanpa pengambilan data ulang), seluruh model pada Sprint 1 berada di sekitar tebakan acak (`val_macro_f1` 0,2247–0,4486; acak 0,33). Sprint 2 memfokuskan diagnostik penyebab hilangnya sinyal jarak dan uji ablation pada protokol yang seragam.

---

## Protokol
- **Mengapa Sprint 1 gagal / belum menjawab kasus (fakta terukur):**
  1. **Level suara hampir datar antar jarak:** pada 67 kondisi berucapan jelas di Sprint 1, rata-rata level puncak pita suara hanya `−61,4 / −61,5 / −62,4 dB` untuk `1 / 2 / 3 m` (hanya turun ~1 dB, padahal hukum kuadrat terbalik memperkirakan penurunan sekitar ~9,5 dB). *Dugaan:* fitur Automatic Gain Control (AGC) dan peredam bising peramban aktif saat perekaman web (belum terverifikasi langsung di `rekam-web.json` karena tidak tercatat).
  2. **Porsi hening tinggi & tidak seimbang antar partisipan:** sekitar 70% kondisi Sprint 1 tergolong lemah (107) atau hening (51), hanya ±67 ucapan yang jelas; partisipan validasi `P04` memiliki 70–75% sampel nol tepat pada blok `1 m` dan `2 m`, serta 10 kondisi jatuh di celah antar-potongan audio.
  3. **Ucapan terlambat & keterbatasan ukuran split:** rata-rata puncak ucapan muncul ±2,2 detik setelah `t_mulai_host` sehingga jendela protokol `1,0–2,0 s` sering meleset; split per partisipan (`P01–P03` = 135 latih, `P04` = 45 validasi, `P05` = 45 uji tidak disentuh) membuat validasi hanya berasal dari 1 penutur.
- **Metrik:**
  - Metrik utama: `val_macro_f1` (F1-makro pada validasi `P04`).
  - Metrik pendukung: `val_acc`, F1 per kelas jarak (`1 m`, `2 m`, `3 m`), dan galat rata-rata (m) *[MENUNGGU SCRIPT ANALISIS SPRINT 2]*.
- **Seed & batas evaluasi:**
  - Split beku per partisipan (`seed 2026`), `PYTHONHASHSEED=0`, anggaran komputasi ≤ 20 menit per run di CPU.
  - Aturan seed Status L3: 3 seed (`1, 2, 3`) hanya dipakai pada jalur yang melampaui tebakan acak atau untuk komparasi tim; data uji (`P05`, `--final`) **tidak dievaluasi** pada Sprint 2.
  - `data_hash` resmi Sprint 2: **[MENUNGGU MERGE PROTOKOL SPRINT 2]**.

---

## Hasil

### Komparasi Model (`run_all.py --seeds 1 2 3`)
> **[MENUNGGU HASIL `run_all.py --seeds 1 2 3` SPRINT 2]**

| NIM | Jalur / Model | val_acc (rerata ± sb) | val_macro_f1 (rerata ± sb) | Parameter | Durasi rerata (s) | Catatan |
|---|---|---|---|---|---|---|
| baseline | Pembanding non-DL | — | — | — | — | Batas bawah non-DL |
| 123450008 | Transfer Learning (`tl`) | — | — | — | — | — |
| 123450036 | CNN (`cnn`) | — | — | — | — | — |
| 123450061 | Autoencoder (`ae`) | — | — | — | — | — |
| 123450065 | Transformer (`trf`) | — | — | 77.891 | — | — |

### Ringkasan Ablation Tiap Jalur (≥ 2 Varian)
> **[MENUNGGU HASIL FINAL DI `models/<nim>/catatan.md` SETELAH PROTOKOL SPRINT 2 MASUK `main`]**

- **Pembanding non-DL (`123450036`):** —
- **CNN (`123450036`):** —
- **TL (`123450008`):** —
- **AE (`123450061`):** —
- **Transformer (`123450065`):** —

---

## Analisis
> Pisahkan secara tegas antara **fakta eksperimen**, **interpretasi**, dan **dugaan**.

1. **AGC vs petunjuk level (dBFS):**
   - *Fakta:* **[MENUNGGU TABEL dBFS `src.protokol.mutu` / HASIL FINAL]**.
   - *Dugaan:* jika akurasi fitur level saja (`L0`) setara acak, penguatan otomatis (AGC) menghapus perbedaan amplitudo antar jarak `1 / 2 / 3 m`.
2. **Fitur ruang (DRR / rasio energi awal–akhir) tanpa petunjuk level:**
   - *Fakta:* **[MENUNGGU HASIL ABLATION `F0` vs `F1` TIAP JALUR]**.
   - *Interpretasi:* menelaah apakah ciri warna ruang/gema cukup untuk membedakan jarak pada data kecil (135 kondisi latih) dan validasi 1 penutur.
3. **Keterbatasan data kecil & pengaruh sidik blok/penutur:**
   - *Fakta:* **[MENUNGGU HASIL ABLATION `B0` vs `B1` / KONTROL LABEL ACAK]**.
   - *Batas berlaku:** hasil Sprint 2 tidak boleh digeneralisasi ke kondisi nyata tanpa perekaman baru yang menonaktifkan AGC dan memperbaiki keselarasan jendela ucapan.

---

## Rekomendasi
- **Purwarupa B-min (Sprint 2, Status L3):** **[MENUNGGU PENENTUAN JALUR & EKSPOR B-min OLEH 123450061 SETELAH `hasil_komparasi.md` JADI]**
  - Jalur terpilih / status kelayakan: —
  - Ukuran berkas (KB) & latensi CPU (ms): —
  - Alasan (F1 setelah level/jarak terukur + latensi/ukuran + disclaimer batas data): —
- **Syarat wajib sebelum evaluasi data uji (`--final`):**
  1. Pengambilan/perbaikan data dengan AGC & peredam bising peramban dinonaktifkan serta pencatatan status audio pada metadata.
  2. Penyelarasan jendela ke ucapan aktif dan verifikasi kecukupan jumlah ucapan jelas per partisipan dan jarak.

---

## Pembagian Kerja

| Anggota | NIM | Jalur | Ablation yang Dikerjakan | Bagian Laporan yang Ditulis |
|---|---|---|---|---|
| Nabyla Sharfina | 123450008 | TL (`tl`) & Penjaga Data | Bukti AGC / Fitur ruang / Lintas blok *(lengkapi setelah PR)* | Protokol, diagnostik mutu data, hasil & analisis TL |
| Rosalia Siregar | 123450036 | CNN (`cnn`) & Non-DL | Ablation non-DL (fitur ruang/bobot) & ≥ 2 ablation CNN *(lengkapi setelah PR)* | Hasil & analisis CNN serta pembanding non-DL |
| Erma Daniar Safitri | 123450061 | AE (`ae`) & Purwarupa B-min | ≥ 2 ablation AE & ekspor/diagnostik B-min *(lengkapi setelah PR)* | Hasil & analisis AE serta bagian Rekomendasi / B-min |
| Giofani Aristyo | 123450065 | Transformer (`trf`) & Integrator | Bukti AGC (`L0` vs `L1`), Fitur ruang (`F0` vs `F1`), Validasi acak vs lintas blok (`B0` vs `B1`) | Ringkasan, penyusunan Protokol, integrasi komparasi (`run_all.py`), hasil & analisis Transformer |
