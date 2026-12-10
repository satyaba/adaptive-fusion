# Ringkasan Hasil (paper)

Rekap lintas dataset untuk metode **GMM-based fusion router (Dynamic Fusion)** vs **Global Fusion**.
Tabel dihasilkan otomatis oleh `scripts/paper_results.py` → `results/paper_results.md` +
`results/paper_results.csv` dari `gmm_router_summary.json` tiap dataset (aturan 6 `AGENTS.md`).

## Cara membaca

- Baris **Global ...** = baseline: satu operator fusion untuk semua sampel.
- Baris **Dynamic** = metode usulan: router memilih operator per sampel.
- Pertanyaan utama: apakah Dynamic mengalahkan **Global terbaik (by val)** dan mendekati **Oracle**,
  dan apakah ia berbeda dari **router mayoritas** (kalau sama, router tidak belajar apa-apa).
- Semua angka = test set, mean ± std antar 3 seed.

## Istilah

| Istilah | Arti |
|---|---|
| Accuracy | proporsi prediksi benar pada test set. |
| F1 (kelas positif) | harmonic mean precision dan recall untuk kelas positif. |
| ROC-AUC | kualitas ranking probabilitas; 0.5 = acak, 1.0 = sempurna. |
| Global Fusion | satu operator fusion yang sama dipakai untuk semua sampel (baseline). |
| mean / concat / cross_attn | tiga operator penggabungan modalitas yang dibandingkan. |
| cross_attn | query = satu modalitas, key/value = sisanya (self-attention). |
| Global terbaik (by val) | operator global dengan akurasi validasi tertinggi; dipilih di val. |
| Dynamic Fusion (GMM+MLP) | metode usulan: router memilih operator terbaik per sampel. |
| GMM | Gaussian Mixture Model; posterior cluster per sampel jadi sinyal routing. |
| MLP router | jaringan kecil: sinyal routing → pilihan salah satu operator. |
| Label router (OOF) | target router: operator dengan P(kelas benar) tertinggi, dihitung out-of-fold. |
| OOF (out-of-fold) | prediksi dari model yang tidak melihat sampel itu saat latih (anti-kebocoran). |
| Router mayoritas | baseline selalu memilih operator terbanyak; jika Dynamic ~ ini, router tak belajar. |
| Router acak | baseline memilih operator acak per sampel. |
| Oracle | batas atas: pilih operator yang benar bila ada; memakai label test (bukan pembanding adil). |
| Oracle gap | oracle − akurasi baris = ruang perbaikan teoretis yang belum terambil. |
| Dynamic − Global terbaik | selisih akurasi; positif berarti Dynamic menang. |
| McNemar | uji pasangan pada sampel yang tidak sepakat; p kecil (dan b>c) = beda signifikan. |
| b / c (McNemar) | b = benar di Dynamic salah di Global; c = sebaliknya. |
| seed | nomor inisialisasi acak; 3 seed dilaporkan sebagai mean ± std. |
| Kontrol permutasi | uji null: acak label router lalu ulangi seleksi (lihat `router_selection/seed*.json`). |
| val / test | val untuk memilih keputusan; test dievaluasi sekali di akhir. |

## Dataset yang disertakan

| Dataset | Eksperimen | Status | Sumber ringkasan |
|---|---|---|---|
| Clothing_Shoes_and_Jewelry 85k | EXP-003 | T7 selesai | `results/clothing_85k/gmm_router_summary.json` |
| Electronics 85k | EXP-004 | T7 selesai | `results/electronics_85k/gmm_router_summary.json` |
| CMU-MOSEI | EXP-005 | T7 selesai | `results/mosei/gmm_router_summary.json` |

**Appliances tidak disertakan**: hanya punya artefak tahap dev (train/val) dan laporan sementara
(validasi); T7 (test) belum pernah dijalankan dan data mentahnya tidak ada di repo
(`EXP-001`/`EXP-002` masih "belum dijalankan").

## Accuracy (test, mean ± std antar 3 seed)

| Baris | Clothing 85k | Electronics 85k | MOSEI |
|---|---|---|---|
| Global mean | 0.9515 ± 0.0014 | 0.9524 ± 0.0002 | 0.8022 ± 0.0035 |
| Global concat | 0.9520 ± 0.0013 | 0.9518 ± 0.0015 | 0.7984 ± 0.0016 |
| Global cross_attn | 0.9518 ± 0.0006 | 0.9532 ± 0.0003 | 0.7723 ± 0.0084 |
| Global terbaik (by val) | 0.9517 ± 0.0006 | 0.9528 ± 0.0009 | 0.7977 ± 0.0004 |
| **Dynamic (GMM+MLP)** | 0.9516 ± 0.0009 | 0.9529 ± 0.0010 | 0.7971 ± 0.0052 |
| Router mayoritas | 0.9518 ± 0.0006 | 0.9529 ± 0.0007 | 0.8022 ± 0.0035 |
| Router acak | 0.9519 ± 0.0012 | 0.9524 ± 0.0009 | 0.7902 ± 0.0024 |
| Oracle (batas atas) | 0.9624 ± 0.0017 | 0.9608 ± 0.0017 | 0.8634 ± 0.0016 |

F1 dan ROC-AUC ada di `results/paper_results.md`.

## Dynamic − Global terbaik (accuracy)

| Dataset | mean ± std | per seed (42/43/44) |
|---|---|---|
| Clothing 85k | −0.0002 ± 0.0004 | +0.0002, −0.0005, −0.0003 |
| Electronics 85k | +0.0002 ± 0.0003 | +0.0000, +0.0000, +0.0005 |
| MOSEI | −0.0006 ± 0.0051 | +0.0006, −0.0062, +0.0036 |

## Oracle gap

| Dataset | oracle − dynamic | oracle − global terbaik (val) |
|---|---|---|
| Clothing 85k | +0.0108 | +0.0106 |
| Electronics 85k | +0.0079 | +0.0081 |
| MOSEI | +0.0663 | +0.0656 |

## McNemar (Dynamic vs Global terbaik, per seed: b / c / p)

| Dataset | per seed |
|---|---|
| Clothing 85k | 42: 71/67/0.799 (cross_attn); 43: 21/29/0.322 (cross_attn); 44: 25/30/0.590 (mean) |
| Electronics 85k | 42: 4/4/1.000 (concat); 43: 0/0/1.000 (cross_attn); 44: 23/14/0.188 (concat) |
| MOSEI | 42: 98/95/0.886 (mean); 43: 70/99/0.031 (concat); 44: 103/86/0.244 (concat) |

## Inti temuan

- **Hipotesis tidak didukung di ketiga dataset.** Dynamic ≈ Global terbaik (selisih ≤ 0.001) dan
  ≈ router mayoritas; McNemar tidak konsisten (satu seed MOSEI p=0.031, tetapi arahnya Global lebih baik).
- **Oracle gap nyata tetapi tidak terambil** (0.008–0.066), paling besar di MOSEI — komplementaritas
  ada, router tak menemukannya.
- **Konsisten lintas dataset dan lintas signal.** Termasuk ketika sinyalnya diganti dari GMM-embedding
  (kita) ke deskriptor interaksi φ (proyek conditional, gain −0.0003). Bottleneck-nya bukan router,
  melainkan **pool expert yang berbagi input yang sama**.

## Keterbatasan

- MOSEI: oracle kita (definisi "salah satu dari tiga classifier independen benar") tidak sebanding
  langsung dengan oracle proyek conditional (expert berbagi proyeksi); seed juga berbeda (42/43/44 vs 0/1/2).
- Kontrol permutasi (20×, p minimum ≈ 0.048) ada di `router_selection/seed*.json`, belum diringkas di sini.
- Satu run per dataset; split tetap; bukan studi kekokohan.
