# Spesifikasi: Notebook Dataset-Agnostik (BYOE) + Tuning

> Dokumen acuan untuk alur **dataset-agnostik** berbasis notebook. Tujuan: menjalankan metode
> GMM-based fusion router (`docs/spec-gmm-router.md`) pada dataset apa pun yang sudah punya
> **embedding siap pakai** (bring-your-own-embeddings), mis. fitur MOSEI dari proyek conditional
> fusion, tanpa mengubah kode inti metode. Jika ada yang tidak tercakup, **tanya**, jangan berasumsi.

## 1. Tujuan

Menjalankan pipeline T3–T7 (Global vs Dynamic Fusion) pada dataset non-Amazon dengan:

- **Ingesti generik**: `{modalitas: array[n, d]}` + label, dibaca dari `.npy`/`.npz` dan file label.
- **Notebook tipis**: notebook hanya berisi konfigurasi, ingesti, orkestrasi, dan tampilan; metode
  tetap satu sumber di paket `adaptive_fusion`.
- **Dua lapis tuning** (dipilih di **val**): hyperparameter training dan ruang pencarian router.

## 2. Keputusan yang disepakati (2026-12-09)

| # | Keputusan | Alasan |
|---|---|---|
| N1 | Notebook = **thin driver** yang `import adaptive_fusion` dan memanggil fungsi tahap; metode tidak disalin ke notebook. | Menjaga satu sumber kebenaran; hasil tetap sebanding dengan pipeline CLI. |
| N2 | Sumber data = **file fitur yang sudah ada** (`.npy`/`.npz` per modalitas + label). Notebook tidak membangun fitur dari urutan mentah. | Fitur MOSEI sudah diproduksi `adaptive_fusion.ipynb` di proyek lain; cukup dikonsumsi. |
| N3 | **Refactor breaking boleh**; `run_id` lama boleh berubah. | Fokus pada desain bersih, bukan kompatibilitas artefak lama. |
| N4 | Tuning mencakup **hyperparameter training** dan **ruang pencarian router**, keduanya di val. | Inti permintaan "tune further". |
| N5 | Jumlah modalitas arbitrer (≥ 3 untuk `cross_attn`); nama modalitas arbitrer. | BYOE; MOSEI = `text/audio/visual`. |

## 3. Kontrak data generik

Tipe data inti tetap netral dan dipindah ke `src/adaptive_fusion/data/base.py`:

- `MultimodalData`: `features: dict[nama → array[n, d]]`, `y[n]`, `source_row[n]`, `source_fingerprint`.
- `Split` (train/val/test) + `DevSplit` (train/val saja; tahap dev tidak bisa menyentuh test).
- `make_split`, `check_split`, `save_split`, `load_split` (sudah generik).
- **Baru**: `dataset_from_arrays(dataset_id, features, y, ...)` — membangun `MultimodalData` dari
  array in-memory dengan validasi bentuk/nilai, `source_row` default `arange(n)`.
- **Baru**: `fingerprint_arrays(features, y)` — fingerprint deterministik dari isi array.

Loader generik di `src/adaptive_fusion/data/generic.py`:

- `FeatureSpec(path, key=None)`: `.npy` bila `key is None`, selain itu ambil `key` dari `.npz`.
- `LabelSpec(path, column=None, min_rating=None)`:
  - `column is None` → `.npy` 1-D label integer;
  - `column` diisi → kolom CSV; bila `min_rating` diisi → `(nilai >= min_rating)` (biner), selain itu
    nilai kolom dipakai langsung.
- `load_embeddings_dataset(dataset_id, features, labels)`:
  1. baca semua modalitas + label;
  2. cek panjang cocok;
  3. mask valid = baris dengan semua modalitas finite (pola sama dengan `load_amazon`);
  4. `source_row = np.flatnonzero(valid)`;
  5. fingerprint = SHA256 hash file tiap modalitas + aturan label;
  6. kembalikan `MultimodalData`.

Loader Amazon lama tetap ada sebagai salah satu adapter (`data/amazon.py`), yang mengimpor tipe
inti dari `data/base.py` supaya impor lama (`from adaptive_fusion.data.amazon import ...`) tetap jalan.

## 4. Seam `context_from_arrays`

Fungsi publik di `experiments/gmm_router.py`:

```python
context_from_arrays(
    cfg: ExperimentConfig,
    data: MultimodalData,
    *,
    split: Split | None = None,
    split_seed: int = 42, test_size: float = 0.2, val_size: float = 0.2,
    base: Path | None = None,
) -> Context
```

- Bila `split is None` → `make_split(data.y, ...)`; validasi dengan `check_split`.
- Simpan/verifikasi `split.json` di `base / cfg.paths["processed"] / dataset_id / split.json`
  (idempoten, seperti `data.amazon.prepare`).
- Kembalikan `Context` yang siap dipakai `stage_full/oof/select/test` dan `summarize`.
- `ExperimentConfig` pada jalur ini tidak butuh `data_config` (dipakai hanya oleh `build_context`).

## 5. Dua tahap tuning (val-only)

### 5a. Training search (`tune-full`, sebelum `full`)

- Grid `TrainConfig` (mis. `d_branch`, `d_fusion`, `hidden`, `lr`), field tetap di blok `fixed`.
- Untuk tiap metode: latih tiap kandidat di train, nilai di val, pilih terbaik menurut kriteria
  (`val_loss` default; `val_acc` opsional).
- Bekukan pemenang per metode ke `results/<dataset_id>/<run_id>/training_selection/seed<s>.json`;
  hash-nya ikut ke `config_sha256` tahap `full`, sehingga perubahan pilihan menghasilkan `run_id` baru.
- `full` dan `oof` membaca `TrainConfig` yang dibekukan, bukan blok statis.

### 5b. Router search (`select`)

- Generalisasi `gmm_grid`/`router_grid` menjadi registry **featurizer** (default `gmm`; ruang untuk
  `pca_only`/`raw`/deskriptor interaksi di masa depan) dan **head router** (default `mlp`).
- Kriteria seleksi tetap akurasi Dynamic di val (Q4); kontrol permutasi tetap **mengulang seluruh
  prosedur seleksi** (GMM-006).

### Parameter yang bisa dikonfigurasi per metode

- `cross_attn` saat ini defaultnya query = sumber pertama hasil urut (alfabetis). Untuk BYOE ini
  berbahaya (MOSEI urut → `audio`). Tambah field `cross_attn_query_source` di `TrainConfig` yang
  diteruskan sebagai `query_source` ke modul fusion.

## 6. Struktur notebook

| Sel | Isi | Catatan |
|---|---|---|
| 1. Config | `dataset_id`, path fitur + nama modalitas, spec label, spec split, `methods`, `query_source`, seed, device, blok `search.training`/`search.router`/`permutation` | satu dict, cermin `configs/experiments/*.yaml` |
| 2. Ingest | `load_embeddings_dataset(...)` → `MultimodalData` | buang baris non-finite, fingerprint sumber |
| 3. Split + Context | `make_split` → `save_split` → `context_from_arrays` | base mis. `runs/<dataset_id>` |
| 4. Dev: training search | per seed, per metode → bekukan `TrainConfig` | hanya val |
| 5. Dev: full/oof/select | jalankan tahap dengan konfigurasi beku; grid router + permutasi | hanya val |
| 6. Test | `stage_test` + `summarize` | **satu-satunya** sel yang menyentuh test; paling akhir |
| 7. Tampilan | tabel rekap + gambar dari JSON tersimpan | dibaca dari artefak, tidak diketik manual |

## 7. Rencana tugas (satu tugas = satu PR)

| Tugas | Isi | Output | Tes minimal |
|---|---|---|---|
| **P0** | `data/base.py` (tipe inti + `dataset_from_arrays` + `fingerprint_arrays`), `data/generic.py` (loader + spec), `cross_attn_query_source`, `context_from_arrays` | modul data generik + seam context | jalur array memberi `run_id` sama dengan jalur CLI bila fingerprint & split sama; `query_source` dipatuhi; fingerprint berubah saat file/aturan berubah |
| **P1** | Tahap `tune-full` (grid `TrainConfig`, kriteria val) + artefak beku; `full`/`oof` memakainya | `experiments/tune.py`, `training_selection/*.json` | memilih argmin val loss; hash pilihan masuk `run_id` hilir; indeks test tidak terjangkau |
| **P2** | Registry featurizer/head router; kontrol permutasi tetap | `router/featurizers/*`, `selection.py` | menambah featurizer tanpa mengubah inti; permutasi tetap mengulang seleksi penuh |
| **P3** | Notebook `notebooks/dataset_agnostic_gmm_router.ipynb` | notebook | jalan end-to-end pada fixture sintetis |
| **P4** | Validasi: reproduksi angka zip lewat notebook; jalankan fitur MOSEI; bandingkan conditional fusion | hasil di `results/` | paritas `context_from_arrays` vs `build_context` |
| **P5** | Dokumen ini + cara menambah dataset | `docs/notebook-dataset-agnostic.md` | — |

**Status:** P0 selesai (2026-12-09; `data/base.py`, `data/generic.py`, `cross_attn_query_source`,
`context_from_arrays`, lint bersih, 85 tes lulus). P1 selesai (tahap pencarian training di dalam
`full` via `search.training`, artefak `training_selection/seed<s>.json`, `oof`/`test` memuat
arsitektur terpilih). P2 selesai (registry featurizer `router/featurizers.py` + head
`router/heads.py`; `gmm`/`mlp` terdaftar; `select`/`test` lewat registry; skema JSON lama
`selected.gmm`/`selected.router` dipertahankan untuk skrip laporan; 88 tes lulus). P3 selesai
(notebook `notebooks/dataset_agnostic_gmm_router.ipynb` + helper `run_dev`/`run_test`; dieksekusi
end-to-end pada data sintetis). P4 selesai (split eksternal + notebook `SPLIT`; run MOSEI di Colab
via `configs/byoe/mosei_colab.yaml`; `scripts/compare_mosei.py`; `docs/eksperimen/EXP-005-mosei.md`).
P5 sebagian (dokumen alur + EXP-005; contoh dataset "hello world" belum).

## 8. Checklist kebocoran (wajib dicek reviewer)

- [ ] Scaler/PCA/GMM (dan deskriptor apa pun) di-fit hanya di **train**.
- [ ] Label router train berasal dari OOF (fold model tidak pernah melihat sampel yang ia beri label).
- [ ] Grid training dan router dipilih **di val**; tidak ada metrik/keptusan dari test sebelum sel terakhir.
- [ ] `context_from_arrays` tidak membaca test; `split.json` diverifikasi seperti jalur Amazon.
- [ ] Semua artefak punya `dataset_id`, fingerprint, `split_sha256`, config, dan hash upstream yang cocok.
- [ ] `methods` dan `query_source` tercatat di identitas run.

## 9. Catatan MOSEI (dataset contoh)

Fakta dari `adaptive_fusion.ipynb` / `conditional_fusion.ipynb` (proyek conditional fusion):

- **Modalitas**: `text` (GloVe 300), `audio` (COVAREP 74), `visual` (FACET42 35). Urutan cabang
  `["text","audio","visual"]`; `cross_attn` query = **text** (cabang pertama) → set
  `cross_attn_query_source: text`.
- **Label**: `sentiment >= 0.0` → 1 (`LabelSpec(path, column="sentiment", min_rating=0.0)`).
- **File**: `mosei_text_feat.npy`, `mosei_audio_feat.npy`, `mosei_visual_feat.npy`, `mosei_meta.csv`
  (kolom `sentiment`, `text_len`, `audio_len`, `visual_len`, `split`).
- **Split**: partisi resmi MOSEI (train/valid/test) di kolom `split`, **bukan** stratified sendiri →
  pakai `SPLIT = {"path": meta, "column": "split"}` (lihat `split_from_column`).
- **Preprocessing**: `audio` & `visual` sudah distandardisasi dengan statistik train; `text` pooled
  mentah. Fusion kita memakai fitur apa adanya; scaler internal GMM tetap fit di train.
- **Hyperparameter protokol pembanding**: `D_BRANCH=D_FUSION=512`, `HIDDEN=256`, `BATCH=128`,
  `EPOCHS=30`, `PATIENCE=5`, `LR=1e-3`, `WD=1e-4`. `adaptive_fusion` seed `[42,43,44]`;
  `conditional_fusion` seed `[0,1,2]` (catat perbedaan ini saat membandingkan).
- **Metode pembanding (conditional)**: deskriptor interaksi φ (redundancy/uniqueness/synergy),
  GMM diagonal K′ via BIC, router MLP `ROUTER_HIDDEN=64`, τ anneal 1.0→0.1, load-balancing 0.01;
  evaluasi R2 (soft) / R3 (hard top-1), baseline `GlobalMean/GlobalConcat/GlobalCrossAttn`,
  oracle, best-single.
- **P4**: jalankan MOSEI lewat notebook ini (split resmi, `cross_attn_query_source=text`), bandingkan
  Dynamic kita vs best-global/oracle terhadap angka R2/R3 proyek conditional. Untuk setara, matikan
  `search` (pakai hyperparameter tetap di atas); signal kita = GMM pada embedding (bukan φ) — itu inti
  perbandingannya.
- Skrip laporan khusus Amazon (`laporan_*.py`) **tidak** dipakai notebook; tampilan cukup helper kecil di atas `summarize` + JSON per seed.
- **Colab**: `configs/byoe/mosei_colab.yaml` menulis artefak ke Google Drive lewat `base:` (bukan disk VM yang sementara); flag `--base` menimpanya.
- Script referensi dari proyek lain (mis. `tier0_shift.py`) ditaruh di luar lint (lihat `pyproject.toml`).

### 9a. Angka referensi MOSEI (dari output notebook yang disimpan)

`adaptive_fusion.ipynb` (global, seed 42/43/44, split resmi, EPOCHS=30/PATIENCE=5):
mean **0.8002 ± 0.0019**, concat **0.7972 ± 0.0037**, cross_attn **0.7755 ± 0.0055**;
best fixed = mean; oracle gap **0.0808**.

`conditional_fusion.ipynb` (R2/R3 + global ablatif, seed 0/1/2):
GlobalMean **0.8039**, GlobalConcat **0.8038**, GlobalCrossAttn **0.7826**, BestSingle **0.8054** (concat);
Oracle **0.9045**; R2_soft **0.8036**, R3_hard **0.8012**; routing gain vs best global **−0.0003**;
GMM K′=8; H3: winning expert tidak bergeser antar regime (concat dominan ~0.43–0.58 di tiap regime).
Kesimpulan proyek itu di MOSEI: **routing juga tidak menang** meski oracle gap besar (~0.10).

Perbandingan kita: jalankan Dynamic (signal GMM embedding) pada split resmi yang sama; bandingkan
`dynamic`, `best_global_by_val`, `oracle`, dan `dynamic_minus_best_global` dari `gmm_router_summary.json`.

## 10. Yang di luar lingkup

- Membangun fitur dari data mentah (pooling sekuens, standardisasi) di dalam notebook.
- Menambah/mengganti encoder, metode fusion baru (kecuali registry disiapkan di P2).
- Menulis ulang skrip laporan Amazon menjadi generik.

## 11. Catatan platform (Windows)

Pipeline semula memakai ``fcntl`` (Unix). Agar notebook jalan di Windows, ``_run_lock`` memakai
``flock`` di POSIX dan ``msvcrt.locking`` di Windows (helper ``_acquire_lock``/``_release_lock``).
Tes inode/flock yang khusus POSIX dilewati di Windows (``skipif``), bukan dilemahkan. Perubahan ini
mengubah ``code_fingerprint`` sehingga ``run_id`` lama (termasuk hasil Appliances/Clothing/Electronics)
tidak lagi cocok dan perlu dijalankan ulang.

