# Alur Proyek (versi sederhana)

> Penjelasan ringan untuk anggota tim yang belum mengikuti detail teknis. Untuk angka lengkap lihat
> `docs/eksperimen/ringkasan-hasil.md` dan `results/paper_results.md`; untuk spesifikasi ketat lihat
> `docs/spec-gmm-router.md`.

## 1. Pertanyaannya

Kita punya tiga modalitas per sampel (mis. gambar + judul + teks). Untuk menggabungkannya ada beberapa
"operator fusion" (`mean`, `concat`, `cross_attn`). **Pertanyaan:** apakah operator terbaik **berbeda
antar sampel**, dan kalau ya, bisakah kita **memilih operator per sampel** dan mendapat akurasi lebih
tinggi daripada memakai satu operator untuk semua?

Metode usulan kita: **Dynamic Fusion** — sebuah "router" memilih satu operator per sampel. Pembandingnya:
**Global Fusion** — satu operator untuk semua sampel.

## 2. Analogi

Bayangkan tiga ahli (operator fusion) yang masing-masing merangkum tiga modalitas dengan cara berbeda.
Alih-alih memutuskan "dari sekarang semua sampel diproses oleh ahli `mean`", kita ingin **per pasien
memilih ahli yang paling tepat**. Kita berharap pasien "tipe A" lebih cocok ke ahli 1 dan "tipe B" ke
ahli 2. Yang kita bangun adalah **resepsionis (router)** yang menebak tipe pasien lalu mengarahkannya.
Pertanyaan risetnya: apakah resepsionis ini benar-benar menambah nilai, atau sia-sia karena semua ahli
sebenarnya mirip?

## 3. Alur besar

```
data (embedding 3 modalitas + label)
   │
   ▼
[T3 full]    latih 3 model global (mean, concat, cross_attn)  ← ini "tiga ahli"
   │
   ▼
[T4 oof]     tiap sampel train diberi label "ahli mana yang benar" (out-of-fold)
   │
   ▼
[T5/T6 select] buat sinyal routing (GMM) + latih router (MLP), pilih konfigurasi di val
   │
   ▼
[T7 test]    evaluasi SEKALI: Dynamic vs Global vs mayoritas/acak vs oracle
   │
   ▼
[rekap]      mean ± std antar seed → tabel hasil
```

## 4. Tahap demi tahap

- **Data.** Setiap sampel = beberapa modalitas (array embedding) + satu label. Semua dipisah
  menjadi **train / val / test**. Tidak ada label yang bocor antar tahap.
- **T3 `full`.** Latih tiga model klasifikasi penuh (bukan cuma "mekanisme fusion"): masing-masing
  punya proyeksi modalitas + operator fusion + head klasifikasi. Ini baseline Global.
- **T4 `oof`.** Untuk melatih router, kita butuh tahu "di sampel ini, ahli mana yang jawabannya benar".
  Masalahnya, model hafal data train (confidence hampir 1.0). Solusinya **out-of-fold**: bagi train
  jadi 5 bagian; tiap bagian diprediksi oleh model yang **tidak pernah melihatnya**. Hasilnya label
  jujur untuk router.
- **T5/T6 `select`.** Bangun sinyal routing = GMM pada embedding → posterior cluster per sampel.
  Latih router (MLP kecil) memetakan sinyal → pilihan ahli. Pilih konfigurasi terbaik **di val**,
  plus **kontrol permutasi** (lihat §5).
- **T7 `test`.** Dengan semua keputusan dibekukan, hitung akurasi Dynamic, Global, router mayoritas,
  router acak, dan oracle. Test hanya disentuh sekali.
- **Rekap.** Rata-rata ± simpangan baku antar 3 seed.

Untuk dataset lain, alur yang sama bisa dijalankan lewat notebook (`notebooks/dataset_agnostic_gmm_router.ipynb`)
atau CLI (`scripts/run_byoe.py`) dengan embedding siap pakai (bring-your-own-embeddings).

## 5. Keputusan penting & intuisinya

| Keputusan | Intuisi (kenapa begitu) |
|---|---|
| Pakai 3 operator global sebagai baseline | Untuk menang, Dynamic harus mengalahkan "yang terbaik dari ketiga ahli", bukan hanya salah satunya. |
| Router **per sampel** | Hipotesis inti: kebutuhan tiap sampel berbeda; satu operator global mengabaikan itu. |
| Label router dari **OOF**, bukan dari train | Model hafal train → confidence train ≈ 1.0 dan tak berarti. OOF memberi "siapa yang benar" pada sampel yang belum dilihat model. |
| GMM sebagai sinyal, bukan jaringan besar | GMM **tidak memakai label**, jadi tersedia untuk sampel baru; ia meringkas "sampel ini di wilayah mana" dalam beberapa angka. |
| **Standarisasi** sebelum GMM | Norma antar modalitas beda jauh (gambar ≈46 vs teks =1); tanpa scaler, satu modalitas mendominasi. |
| Pilih konfigurasi di **val**, test sekali | Kalau memilih sambil melihat test, itu "meny contekan"; angka test jadi tidak jujur. Test = ujian akhir. |
| **Kontrol permutasi** | Mencoba banyak konfigurasi bisa menang karena hoki. Kita acak label router lalu ulangi seluruh proses seleksi → distribusi "hoki"; sinyal asli harus mengalahkannya. |
| Baseline **mayoritas & acak** | Untuk mengecek router benar-benar belajar. Kalau Dynamic ≈ mayoritas, router tidak menambah apa pun. |
| **Oracle** | Batas atas: kalau kita bisa memilih sempurna per sampel. Menunjukkan berapa besar ruang perbaikan yang ada. |
| **Global terbaik dipilih di val** | Agar Dynamic dibandingkan dengan baseline yang sama-sama tidak melihat test. |
| Seed split **tetap**, seed lain berubah | Semua model diuji pada pembagian data yang sama; yang berubah hanya inisialisasi → perbandingan adil. |
| Setiap run punya **run_id + manifest (hash)** | Tidak ada hasil yang ditimpa diam-diam; tiap angka bisa ditelusuri ke artefaknya (reproduksibilitas). |

## 6. Kenapa hasilnya (sejauh ini) negatif

Inti temuannya: **Dynamic ≈ Global terbaik ≈ router mayoritas, dan uji McNemar tidak signifikan.**
Artinya router tidak menambah nilai.

Alasannya (hipotesis tim): ketiga ahli **menerima input yang sama** dan hanya berbeda di cara
menggabungkan; hasil mereka saling berkorelasi. Jadi "komplementaritas per sampel" yang bisa
dimanfaatkan kecil — kecuali dataset punya ruang perbaikan besar (oracle gap). Di MOSEI oracle gap
besar (~0.066) tetapi router tetap tidak menemukan polanya.

> **Kesimpulan kerja:** bottleneck-nya bukan di router, melainkan di **pool ahli yang terlalu mirip**.
> Arah perbaikan berikutnya: buat ahli yang benar-benar berbeda (modalitas/encoder/tampilan berbeda),
> bukan hanya operator penggabungan berbeda.

## 7. Cara menjalankan

- Amazon (perintah proyek ini): `make router-dev` (train/val) lalu `make router-test` (test + rekap).
- Dataset lain (BYOE): `scripts/run_byoe.py --config configs/byoe/<dataset>.yaml` (mis. `mosei.yaml`),
  atau notebook `notebooks/dataset_agnostic_gmm_router.ipynb`.
- Tabel paper: `make paper-results` → `results/paper_results.md` (+ `.csv`).

## 8. Di mana melihat hasil

- Angka per dataset: `results/<dataset_id>/gmm_router_summary.json`.
- Ringkasan paper (dengan kamus istilah): `results/paper_results.md`, `docs/eksperimen/ringkasan-hasil.md`.
- Catatan tiap eksperimen: `docs/eksperimen/EXP-00{1..5}-*.md`.

## 9. Status singkat

| Dataset | Status |
|---|---|
| Appliances (zip1000/full) | hanya tahap dev (train/val); **test belum dijalankan**, data tidak ada di repo |
| Clothing 85k (EXP-003) | selesai (test) |
| Electronics 85k (EXP-004) | selesai (test) |
| CMU-MOSEI (EXP-005) | selesai (test) |

Istilah teknis (Dynamic, OOF, oracle, McNemar, dll.) dijelaskan singkat di `results/paper_results.md`
bagian **Istilah**.
