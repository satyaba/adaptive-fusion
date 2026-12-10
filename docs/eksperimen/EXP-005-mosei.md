# EXP-005: Global vs Dynamic Fusion pada CMU-MOSEI (BYOE)

**Status:** selesai (test dijalankan sekali di Colab, 2026-12-10). Tabel di bawah dibaca dari
`results/mosei/gmm_router_summary.json` (aturan 6 `AGENTS.md`), bukan diketik manual.

## Tujuan

Menjalankan metode GMM-based fusion router di luar Amazon, pada **CMU-MOSEI** (fitur yang dipakai
proyek conditional fusion), dengan **split resmi** dan **protokol hyperparameter yang disamakan**,
untuk menguji apakah hasil negatif di Amazon/Clothing/Electronics juga muncul di dataset dengan
komplementaritas modalitas yang lebih besar.

## Setup

- Data (`configs/byoe/mosei.yaml`): `mosei_text_feat.npy` (300), `mosei_audio_feat.npy` (74),
  `mosei_visual_feat.npy` (35); label `sentiment >= 0.0` (`mosei_meta.csv`); **split resmi** MOSEI
  dari kolom `split` (`split_from_column`). 22.860 sampel valid: train 16.327 / val 1.871 / test 4.662.
- Protokol = `adaptive_fusion.ipynb`: `D_BRANCH=D_FUSION=512`, `HIDDEN=256`, `BATCH=128`, `EPOCHS=30`,
  `PATIENCE=5`, `LR=1e-3`, `WD=1e-4`; tanpa training search. `cross_attn` query = `text`.
- Signal router kita = GMM pada embedding gabungan (StandardScaler→PCA→GMM), label router dari OOF
  5-fold. Seed 42/43/44. Test dievaluasi sekali di akhir.
- Artefak run (Drive): `.../adaptive_fusion_runs/mosei/results/mosei/`. Ringkasan disalin ke
  `results/mosei/gmm_router_summary.json` (run test: 42 `d2f33e0d702e`, 43 `060318f9e169`,
  44 `5bd418941954`).

## Hasil (test, mean ± std antar 3 seed)

| Baris | Accuracy | F1 | ROC-AUC | Per seed (acc 42/43/44) |
|---|---|---|---|---|
| Global `mean` | 0.8022 ± 0.0035 | 0.8695 | 0.8513 | 0.7982 / 0.8042 / 0.8042 |
| Global `concat` | 0.7984 ± 0.0016 | 0.8669 | 0.8519 | 0.8003 / 0.7975 / 0.7975 |
| Global `cross_attn` | 0.7723 ± 0.0084 | 0.8498 | 0.7996 | 0.7664 / 0.7686 / 0.7819 |
| **Global terbaik (by val)** | 0.7977 ± 0.0004 | 0.8673 | 0.8516 | 0.7982 / 0.7975 / 0.7975 |
| **Dynamic (GMM+MLP)** | 0.7971 ± 0.0052 | 0.8664 | 0.8414 | 0.7988 / 0.7913 / 0.8012 |
| Router mayoritas | 0.8022 ± 0.0035 | 0.8695 | 0.8513 | 0.7982 / 0.8042 / 0.8042 |
| Router acak | 0.7902 ± 0.0024 | 0.8616 | 0.8337 | 0.7891 / 0.7885 / 0.7930 |
| Oracle (batas atas, pakai label test) | 0.8634 ± 0.0016 | – | – | 0.8616 / 0.8649 / 0.8636 |

Dynamic − Global terbaik (by val): **−0.0006 ± 0.0051** (per seed +0.0006, −0.0062, +0.0036).

| Seed | Global terbaik (val) | b | c | p McNemar | Routing test (mean/concat/cross_attn) | Akurasi router |
|---|---|---|---|---|---|---|
| 42 | mean | 98 | 95 | 0.886 | 1798 / 2864 / 0 | 0.335 |
| 43 | concat | 70 | 99 | 0.031 | 0 / 1597 / 3065 | 0.423 |
| 44 | concat | 103 | 86 | 0.244 | 3602 / 1060 / 0 | 0.502 |

b = benar di Dynamic tetapi salah di Global terbaik; c = kebalikannya. Router mengubah ~3.177 dari
4.662 keputusan (~68%), tetapi tidak menambah akurasi.

## Pembanding (angka referensi dari notebook proyek conditional fusion)

| Metode | conditional (seed 0/1/2) | `adaptive_fusion` statik (seed 42/43/44) | kita (seed 42/43/44) |
|---|---|---|---|
| Global `mean` | 0.8039 | 0.8002 | 0.8022 |
| Global `concat` | 0.8038 | 0.7972 | 0.7984 |
| Global `cross_attn` | 0.7826 | 0.7755 | 0.7723 |
| R2 soft / Dynamic | 0.8036 | – | 0.7971 |
| R3 hard | 0.8012 | – | – |
| Oracle | 0.9045 | ~0.881 | 0.8634 |
| Routing gain vs best global | −0.0003 | – | −0.0006 |

Global kita mereproduksi `adaptive_fusion` statik hampir persis (mean 0.8022 vs 0.8002; concat 0.7984
vs 0.7972; cross_attn 0.7723 vs 0.7755).

## Kesimpulan

- **Hipotesis tidak didukung di MOSEI.** Dynamic (0.7971) tidak mengalahkan Global `mean` (0.8022)
  maupun Global terbaik yang dipilih di val (0.7977); rata-rata antar seed selisih −0.0006 dan
  McNemar tidak konsisten (satu seed p=0.031 tetapi arahnya **Global lebih baik**).
- **Dynamic ≈ router mayoritas** (0.7971 vs 0.8022): router cenderung memilih metode mayoritas.
  Akurasi router rendah (~0.42; acak-independen ≈ 0.40) dan pilihannya tidak stabil antar seed
  (cross_attn 0 di seed 42/44; mean 0 di seed 43).
- **Oracle gap besar (~0.061 dari mean) tetapi tidak terambil.** MOSEI punya komplementaritas
  per sampel yang nyata, tetapi signal GMM pada embedding tidak memprediksi pemenang per sampel.
- **Konsisten lintas dataset dan lintas signal.** Amazon (±0), Clothing/Electronics (±0), dan MOSEI
  sekarang juga ±0 — termasuk ketika sinyalnya diganti dari GMM-embedding (kita) ke deskriptor
  interaksi φ (proyek conditional, gain −0.0003). Bukti kuat bahwa bottleneck-nya bukan router,
  melainkan **pool expert yang berbagi input yang sama**.

## Keterbatasan

- Oracle kita (0.8634) **tidak sebanding langsung** dengan oracle proyek conditional (0.9045):
  oracle kita = "salah satu dari tiga classifier independen benar", oracle mereka = expert berbagi
  proyeksi di dalam model routed. Definisinya berbeda.
- Perbedaan seed antar eksperimen (kita 42/43/44; conditional 0/1/2) — split sama (resmi), tetapi
  undian inisialisasi berbeda.
- Sel `select` ~16 menit/seed di CPU Colab; kontrol permutasi 20× (p minimum ≈ 0.048) tidak dicatat
  di ringkasan ini (ada di `router_selection/seed*.json`).
- Satu run per dataset; hanya split resmi; bukan studi kekokohan.
