# Catatan sesi data primer — Tim 27 (Taksiran jarak penutur dari suara)

## Sesi yang dipakai
| Sesi | Isi | Arsip |
|---|---|---|
| `sesi-20261118-082640` (komputer meja, perekam 1.13, `simulasi=False`) | label 225 kondisi + CSV sensor + log | `data/tim27_sesi-20261118-082640.tar.gz` |
| `web-20261118-082645-b400` (laptop tim, NYK NEMESIS USB MIC) | audio mono 48 kHz, 24 potongan × 60 s | `data/tim27_web-20261118-082645-b400.tar` |

Tanggal pengambilan: **18 Nov 2026**, 08:26–08:50 WIB. Rekaman web berjalan sampai akhir sesi
(`peristiwa.csv`: mulai → berhenti, tanpa tab tersembunyi atau mikrofon lepas).

`data_hash` (MANIFEST + `split:2026`): **`ffebe59be53b2e127336c283cfbfa3ce`**

## Jumlah kondisi
- Rencana: 225 kondisi (15 blok × 15). Diterima: **225** (`log.txt`: "kondisi 225/225 selesai"). Selisih: 0.
- Seimbang: 75 kondisi per jarak, 45 per partisipan, 15 per pasangan partisipan × jarak.
- **Kondisi dikeluarkan: tidak ada.** Sesuai arahan pembimbing (28 Nov 2026), Sprint 1 memakai data apa
  adanya; `data/kondisi_dikeluarkan.txt` tidak dibuat.

## Pemeriksaan umum
| Pemeriksaan | Hasil |
|---|---|
| Integritas berkas sesi vs `manifest.json` pengelola (sha256) | Semua cocok, kecuali `log.txt`: berbeda hanya pada baris terakhir ("Selesai. Data di …") yang ditulis setelah manifest dibuat; tanpa baris itu sha256 cocok |
| Cakupan audio per kondisi | 215 kondisi tercakup utuh oleh satu potongan audio; 10 kondisi melewati celah antar-potongan (~0,1–0,3 s, diisi nol): kondisi 11, 29, 35, 70, 88, 98, 134, 159, 167, 212 (cakupan 91,6–99,9%) |
| Penyamaan jam laptop–meja | Ketelitian 90–300 ms (`jam.csv`); latensi mikrofon laptop belum dikoreksi |
| Pemisahan partisipan | Latih P01–P03 (135), validasi P04 (45), uji P05 (45); 0 irisan (`assert` di `data.py`) |

## Pemeriksaan khusus tim
**1. Terdapat 225 kondisi (15 blok × 15 kondisi):** terpenuhi.

**2. Energi rata-rata ucapan turun dari 1 m ke 3 m pada sebagian besar partisipan:** **tidak meyakinkan.**
Level puncak ucapan (pita 300–3400 Hz) per blok:

| Partisipan | 1 m | 2 m | 3 m | 1 m → 3 m |
|---|---|---|---|---|
| P01 | −64,2 dB | −62,4 dB | −64,0 dB | naik 0,2 dB |
| P02 | −64,0 dB | −64,1 dB | −59,6 dB | naik 4,4 dB |
| P03 | −62,7 dB | −67,4 dB | −66,3 dB | turun 3,6 dB |
| P04 | −60,3 dB | −56,4 dB | −61,0 dB | turun 0,7 dB |
| P05 | −64,2 dB | −64,3 dB | −66,0 dB | turun 1,8 dB |

Tiga dari lima partisipan turun, tetapi paling banyak 3,6 dB. Dari 1 m ke 3 m seharusnya turun sekitar
9,5 dB (hukum kuadrat terbalik). Pada 67 kondisi yang ucapannya jelas, rata-rata level hanya −61,4 / −61,5 /
−62,4 dB untuk 1 / 2 / 3 m.

## Temuan mutu audio
- **Ucapan pelan dan banyak hening.** Puncak tiap potongan hanya −28 s.d. −48 dBFS; 4–63% sampel tiap potongan
  bernilai nol persis. Perkiraan per kondisi: ±30% jelas (67), ±48% lemah (107), ±23% hening (51).
- **Partisipan P04 (validasi) paling terdampak:** 70–75% sampel nol pada blok 1 m dan 2 m.
- **Ucapan terlambat.** Rata-rata puncak ucapan ±2,2 s setelah `t_mulai_host`, sehingga jendela protokol
  1,0–2,0 s banyak meleset.
- **Dugaan penyebab:** penyesuaian volume otomatis (AGC) dan peredam bising peramban saat perekaman web,
  yang menyamakan level antar-jarak dan memotong bagian pelan menjadi nol. `rekam-web.json` tidak mencatat
  apakah fitur itu aktif, jadi ini masih dugaan.
- **Akibat:** pada data ini semua jalur dan pembanding non-DL masih di sekitar tebakan acak (F1-makro ±0,2–0,45).
  Kontrol label diacak memberi hasil setara. Pengambilan data ulang tidak memungkinkan; perbaikan dan analisis
  penyebab dikerjakan di Sprint 2.

## Cara menyiapkan data (setiap anggota)
```bash
mkdir -p data/mentah/sesi data/mentah/web
tar -xzf data/tim27_sesi-20261118-082640.tar.gz -C data/mentah/sesi --strip-components=1
tar -xf data/tim27_web-20261118-082645-b400.tar -C data/mentah/web
mkdir -p data/simulasi && mv data/label.csv data/audio data/audio_index.csv data/simulasi/   # bila masih ada data simulasi
python -m src.protokol.data          # memicu pemotong_primer (mode asli) sekali
python -c "from src.common import manifest, split; print(manifest.data_hash(f'split:{split.SEED_SPLIT}'.encode()))"
# harus: ffebe59be53b2e127336c283cfbfa3ce
```
