# AI_LOG — <Nama tim>

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-28 | 123450065 | Claude Code | Alat bantu audit: membaca repo, riwayat PR/cabang, dan `metrics.json` tiap jalur untuk memetakan status kartu Sprint 1 | Status dicocokkan sendiri dengan Papan Tim; urutan prioritas kartu saya tentukan sendiri |
| 2026-11-28 | 123450065 | Claude Code | Alat analisis data: mengukur mutu audio data primer 18 Nov (level ucapan per jarak, porsi hening, posisi ucapan, uji label acak) dan membuat sampel audio untuk didengar | Sampel saya dengarkan sendiri untuk memastikan; laporan ke pembimbing saya tulis dan ringkas sendiri |
| 2026-11-28 | 123450065 | Claude Code | Alat bantu kode: draf `src/protokol/pemotong_primer.py` + patch `data.py`, diuji di salinan sementara sebelum diterapkan | Saya pilih mode `asli` (bukan geser/pusat) sesuai arahan pembimbing; patch saya terapkan, cek `data_hash`, dan ajukan sendiri (PR #20) |
| 2026-11-28 | 123450065 | Claude Code | Alat bantu integrasi: perbaikan `run_all.py` (pembanding non-DL menggantikan baseline starter), `requirements.txt`, uji `run_all` di data primer | Saya putuskan `main` memakai hasil `run_all` dari satu laptop (PR #26) dan mencatat beda hasil antar-laptop untuk Sprint 2 |
| 2026-11-28 | 123450065 | Claude Code | Alat dokumentasi: penelusuran asal artefak Transformer (commit, sha256, uji reproduksi), isi `catatan.md`, log sprint 1 | Komentar ke pembimbing saya ringkas jadi output terminal saja; angka dicocokkan dengan keluaran terminal saya |
| 2026-11-28 | 123450065 | Claude Code | Alat bantu git: langkah branch, merge, dan PR, serta instruksi penyiapan data untuk anggota | Perintah saya jalankan sendiri satu per satu dan output-nya saya periksa sebelum lanjut |
| 2026-11-29 | 123450065 | Claude Code | Alat bantu komunikasi: naskah video demo dan draf pesan untuk tim | Isi dan format pesan saya sesuaikan sendiri sebelum dikirim |
| 2026-12-06 | 123450065 | Gemini | Alat bantu Sprint 2: menyusun panduan kerja tim, membuat skrip `ablation.py` (bukti AGC, fitur ruang, lintas blok), menambahkan CMVN pada `run.py` Transformer, serta memperbarui `run_all.py` (rerata ± sb) dan kerangka `reports/tim.md` | Saya pilih varian CMVN berdasarkan hasil uji 3 seed (`0.3715 ± 0.0473` vs `0.2918` standar), memverifikasi keluaran terminal serta ketidaksesuaian skema `analisis.py` secara langsung, dan memutuskan perbaikan `analisis.py` serta `requirements.txt` |

| 2026-12-08 | 123450061 | ChatGPT | Alat bantu pengembangan AE Sprint 2: menyusun dan memeriksa skrip ablation AGC serta fitur ruang, mengevaluasi hasil empat varian, memeriksa metadata metrics.json, dan menyusun dokumentasi catatan.md serta laporan Sprint 2 | Saya menjalankan kode dan memeriksa output terminal sendiri, mencocokkan metrik dengan metrics.json, memperbaiki metadata model L0 menjadi logistic_regression, serta menyesuaikan analisis dan dokumentasi berdasarkan hasil eksperimen aktual |
