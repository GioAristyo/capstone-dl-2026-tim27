# Protokol Evaluasi Tim — Tim 27 (Taksiran Jarak Penutur dari Suara)

Diisi Penjaga Data & Evaluasi (Nabyla Sharfina - `123450008`), digabung ke `main` lewat *pull request* yang
disetujui pembimbing (Ardika Satria), lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request*
baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Taksiran jarak penutur (1, 2, atau 3 meter) dari suara mikrofon meja |
| Sumber dataset | Data primer Meja Uji Ruang Cerdas 5 V (`t27-jarak-penutur.yaml`, 225 kondisi) & sesi simulasi |
| Jenis tugas (`TUGAS`) | `klasifikasi` (3 kelas jarak) |
| Target / label | Kolom `jarak` pada `label.csv`: `0` (`1 m`), `1` (`2 m`), `2` (`3 m`) |
| Ukuran data latih / validasi / uji | 135 kondisi (60%) / 45 kondisi (20%) / 45 kondisi (20%) — total 225 kondisi |
| Cara split | Pemisahan per grup partisipan (*participant-wise split*): Latih (`P01, P02, P03`), Validasi (`P04`), Uji (`P05`). Diperiksa dengan `assert` di `data.py` agar 0 irisan partisipan |
| Metrik utama untuk komparasi | `macro_f1` (F1-makro; rata-rata ± simpangan dari 3 seed) |
| Pemotongan data primer | `src/protokol/pemotong_primer.py` (dipanggil otomatis oleh `data.muat()` bila `data/label.csv` belum ada dan arsip sudah diekstrak ke `data/mentah/`): potongan audio web 60 s / 48 kHz dipotong per kondisi `[t_mulai_host, +2.5 s)` lalu diturunkan ke 16 kHz. Sprint 1 memakai mode `asli` (apa adanya, arahan pembimbing 28 Nov 2026) |
| Praproses yang sama untuk semua model | 1) Buang 1 detik pertama setiap kondisi; 2) Ambil 1 jendela 1 detik di sekitar ucapan (detik 1.0–2.0 pada 16 kHz); 3) Ekstraksi Log-mel 64 pita (`n_fft=512, hop_length=160`, bentuk `64x101`); 4) Normalisasi z-score (`mean` dan `std`) dihitung dari data latih saja |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop (`cpu laptop`) |
| Evaluasi data uji | Sekali, oleh Penjaga Data, pada sprint terakhir (`--final`), ditambah ukuran ONNX (KB) dan latensi (ms) di laptop meja |
| `data_hash` saat dibekukan | Dihitung otomatis oleh `src.common.manifest` dari `data/MANIFEST.json` (`split:2026`) |

Disetujui pembimbing pada: PR Protokol Tim 27

---

## Pembaruan Sprint 2 — Status L3

Pada Sprint 1 (data primer 18 Nov, mode `asli`, `data_hash` `ffebe59be53b2e127336c283cfbfa3ce`), seluruh model berada di sekitar tebakan acak (F1-makro `0,22–0,45`; acak `0,33`). Diagnostik menunjukkan kekerasan suara antar jarak nyaris datar (`−61,4 / −61,5 / −62,4 dB` untuk `1 / 2 / 3 m` akibat AGC peramban), ~70% sampel lemah/hening (P04 memiliki 70–75% sampel nol pada blok 1 m & 2 m), dan puncak ucapan rata-rata telat ±2,2 s dari `t_mulai_host`.

Karena pengambilan data ulang tidak dilakukan, Sprint 2 dijalankan dengan **Status L3**:

| Aspek | Sprint 1 | Sprint 2 (Status L3) |
|---|---|---|
| Fokus utama | Pelatihan baseline & model DL awal | Diagnostik mutu data (`src.protokol.mutu`), pembuktian ablation (≥ 2/jalur), dan laporan jujur |
| `data_hash` protokol | `ffebe59be53b2e127336c283cfbfa3ce` | `ffebe59be53b2e127336c283cfbfa3ce` (tetap mode `asli`) |
| Aturan *tuning* | Eksplorasi arsitektur awal | **Dilarang *tuning* / *grid search*** pada data yang sinyalnya hampir hilang |
| Aturan seed | Wajib 3 seed penuh | 3 seed hanya jika di atas tebakan acak; cukup **1 seed + diagnostik** jika setara acak (`±0,33`) |
| Data uji (`--final` / P05) | Belum disentuh | **Dilarang keras disentuh** di Sprint 2 |
| Skrip verifikasi tim | `data.py`, `pemotong_primer.py` | Ditambah `src.protokol.mutu`, `src.protokol.analisis`, dan `src/protokol/test_protokol.py` (`pytest`) |
