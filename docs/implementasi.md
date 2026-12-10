# Implementasi: Panduan Teknis

> Untuk anggota tim yang sudah paham konsep (Global vs Dynamic Fusion, router per sampel) tetapi belum
> tahu bagaimana kode dan alurnya diwujudkan. Ringkasan konsep ada di `docs/alur-proyek.md`; spesifikasi
> ketat + keputusan D1–D4/Q0–Q6 ada di `docs/spec-gmm-router.md`.

## 0. Peta cepat

```
configs/data/*.yaml      → sumber data (Amazon)          configs/experiments/*.yaml → protokol eksperimen
configs/byoe/*.yaml      → sumber data BYOE (non-Amazon)  configs/analysis/*.yaml   → analisis Fase A
        │                                                          │
        ▼                                                          ▼
data/… (MultimodalData + Split)                         experiments/gmm_router.py (orkestrator)
        │                                                          │
        └──────────────► train.py ─► models.py ─► fusion/  ◄──────┤  tahap: full → oof → select → test
                         router/ (gmm, mlp, selection) ◄──────────┘  artefak: results/ + checkpoints/
```

## 1. Struktur paket `src/adaptive_fusion/`

| Modul | Isi |
|---|---|
| `data/base.py` | Kontrak netral: `MultimodalData`, `Split`, `DevSplit`, `make_split`, `save_split`, `load_split`, `dataset_from_arrays`, `fingerprint_arrays`. |
| `data/generic.py` | Loader BYOE: `FeatureSpec`, `LabelSpec`, `load_embeddings_dataset`, `split_from_column`. |
| `data/amazon.py` | Adapter Amazon: `DataConfig`, `load_amazon`, `prepare`, `extract_from_zip` (meng-*re-export* tipe inti dari `base.py`). |
| `models.py` | `FusionClassifier` = proyeksi cabang + operator fusion + head. |
| `fusion/base.py` | Kontrak `FusionModule`, registry `register_fusion`/`build_fusion`, `FUSION_REGISTRY`. |
| `fusion/{baselines,cross_attention,layers}.py` | Implementasi `mean`, `concat`, `cross_attn` + blok proyeksi. |
| `train.py` | `TrainConfig`, `build_model`, `train_fusion_model`, `predict_proba`, `resolve_device`. |
| `router/gmm.py` | Sinyal routing GMM: `GMMConfig`, `GMMFeaturizer`, `gmm_grid`, `stack_modalities`. |
| `router/mlp.py` | Head router MLP: `RouterConfig`, `RouterMLP`, `train_router`, `predict_routes`, `router_grid`. |
| `router/labels.py` | `FUSION_METHODS`, `true_class_confidence`, `router_labels`. |
| `router/metrics.py` | `classification_metrics`, `select_per_sample`, `mcnemar_exact`. |
| `router/featurizers.py` / `heads.py` | Registri sinyal (`gmm`, dst.) dan head (`mlp`, dst.) + `FeaturizerCandidate`/`HeadCandidate`. |
| `router/selection.py` | `run_selection`, `permutation_null`, `permutation_summary`, `independent_expectation`, tie-break. |
| `experiments/gmm_router.py` | Orkestrator: `Context`, identitas/`run_id`, tahap `full/oof/select/test`, `summarize`, `context_from_arrays`, `run_dev`/`run_test`, CLI. |
| `utils/artifacts.py` | `make_run_id`, `write_manifest`/`read_manifest`/`verify_manifest`, `sha256_file`/`sha256_json`. |
| `utils/seed.py` | `seed_everything`. |

## 2. Lapisan data

- **`MultimodalData`** = `{nama modalitas → array [n, d]}`, `y [n]`, `source_row [n]`, `source_fingerprint`.
  Semua downstream (model, GMM) hanya butuh `dict[str, ndarray]`, jadi jumlah/nama modalitas bebas.
- **`Split`** = indeks train/val/test **dalam ruang terfilter** (0..n-1). `DevSplit` hanya train+val:
  tahap dev tidak menerima `test`, sehingga tidak bisa menyentuhnya (dipaksa oleh tipe).
- **Dua loader:**
  - `data/amazon.py` → `prepare(DataConfig)` untuk dataset Amazon (CSV + `.npy`).
  - `data/generic.py` → `load_embeddings_dataset(...)` (BYOE) + `split_from_column(...)` bila dataset
    punya split resmi (mis. MOSEI).
  Keduanya menghasilkan `MultimodalData` yang sama; downstream tidak peduli asalnya.
- **`source_fingerprint`** = SHA256 file + aturan label → masuk ke `run_id`, jadi mengganti data
  otomatis menghasilkan run baru.

## 3. Konfigurasi

- **`DataConfig`** (Amazon): `dataset_id`, `raw_dir`, `subset_csv`, `embeddings`, `label_min_rating`
  (atau `label_column`), `split.{seed,test_size,val_size}`.
- **`ExperimentConfig`** (`experiments/gmm_router.py`): `methods`, `seeds`, `device`, `training`
  (`TrainConfig`), `oof.{n_folds,inner_val_size}`, `gmm.*`, `router.*`, `permutation.n_permutations`,
  `evaluation.random_router_stream`, `paths`, `data_config` (opsional), `search` (opsional).
  - `methods` **wajib** sama dengan `FUSION_METHODS = (mean, concat, cross_attn)` (urutan = tie-break).
  - `router.featurizers`/`router.heads` memilih jenis sinyal/head (default `gmm`/`mlp`).
  - `search.training.{criterion,fixed,grid}` menyalakan training-hyperparameter search.

## 4. Model & fusion

- `FusionClassifier(method, input_dims, d_fusion, hidden, n_classes, ...)` =
  `fusion` (yang bervariasi) + `head` Linear→GELU→Dropout→Linear. **Satu "fusion model" = satu
  classifier penuh**, bukan cuma mekanisme merge.
- Setiap operator punya `BranchProjection` (Linear→LayerNorm→GELU) di dalamnya; jadi tiap model
  punya proyeksinya sendiri (bandingkan: proyek conditional fusion memakai proyeksi bersama).
- Operator baru: subkelas `FusionModule`, `@register_fusion("nama")`, otomatis diuji
  `tests/test_fusion_contract.py` (gradien ke semua sumber, urutan key tak berpengaruh, eval()
  independen per sampel). `cross_attn` butuh ≥3 sumber dan punya kwarg `query_source`.

## 5. Training (`train.py`)

- `train_fusion_model(method, features, y, optimizer_idx, selection_idx, cfg, seed, device)`:
  - `optimizer_idx` = indeks untuk gradien; `selection_idx` = indeks untuk memilih checkpoint
    (val loss terendah). Keduanya wajib disjoint dan dicatat di `TrainedModel` (provenance).
  - AdamW + CrossEntropy; head menyesuaikan `n_classes` dari `max(y)+1` (biner/multikelas).
- `predict_proba(...)` = softmax di `eval()`+`no_grad()`, dibatching.
- `TrainConfig.fusion_kwargs(method)` menyuntik `d_branch`, `n_heads`, dan `cross_attn_query_source`.

## 6. Router

- **Sinyal** (`router/gmm.py`): `stack_modalities` (gabung embedding) → `StandardScaler → PCA → GMM`
  di-fit **di train saja** → `posterior [n, K]`. `GMMConfig(pca_dim, covariance_type, n_components)`.
  Ini sinyal **tanpa label** → aman dihitung untuk sampel baru.
- **Head** (`router/mlp.py`): `RouterMLP: [K] → hidden → n_methods` logits; dilatih dengan
  CrossEntropy (opsional bobot kelas), early-stopping di val loss, inferensi `argmax`.
- **Label router** (`labels.py`): `argmax` P(kelas benar) antar operator; seri → urutan
  `mean→concat→cross_attn`. Di train label dibuat **OOF** (lihat §7 T4).
- **Seleksi** (`selection.py`): `run_selection` mencoba semua `(featurizer × head)`, skor = akurasi
  Dynamic di val; seri → `featurizer_tie_key` terkecil (mis. K terkecil). `permutation_null`
  mengulang **seluruh** seleksi dengan label router diacak → distribusi null; `permutation_summary`
  memberi p-value. `independent_expectation = Σ p_j q_j` (baseline diagnostik).
- **Registri** (`featurizers.py`, `heads.py`): `register_featurizer`/`register_head`,
  `build_featurizer`/`build_head`; `FeaturizerCandidate(kind, spec)`/`HeadCandidate(kind, spec)`.
  Menambah jenis baru tidak perlu menyentuh `selection.py`.

## 7. Pipeline (`experiments/gmm_router.py`)

### Identitas run (anti-tabrakan/anti-stale)

- `run_id = sha256(source_fingerprint, split_sha256, config_sha256, upstream_run_id, seed)[:12]`.
- `config_sha256 = sha256({stage_config(stage), code_fingerprint(), {torch,device}})`.
  → mengubah config, kode, device, data, split, atau upstream otomatis menghasilkan `run_id` baru.
- `UPSTREAM = {full: None, oof: full, select: oof, test: select}` — rantai dependensi.
- `_run_stage` mengunci run (`.<run_id>.lock`; POSIX `flock`, Windows `msvcrt`), menolak direktori
  berisi file tanpa manifest, menulis manifest **terakhir** secara atomik, dan idempoten (run yang
  sudah selesai dipakai ulang setelah verifikasi).
- `verify_manifest` menghitung ulang SHA256 semua file keluaran + input upstream; konsumen menolak
  jika tidak cocok.

### Tahap

- **`full` (T3).** Latih model Full per metode di train, checkpoint by val loss. Bila `search.training`
  aktif: `_run_training_search` mencoba grid `TrainConfig` per metode, memilih `val_loss`/`val_acc`
  terbaik, membekukan pilihan. Menulis `checkpoints/<run_id>/full/<method>_seed<s>.pt`,
  `results/<run_id>/full_val/<method>_seed<s>.json`, dan `results/<run_id>/training_selection/seed<s>.json`.
- **`oof` (T4).** `compute_oof`: 5-fold stratified di train; tiap fold dipecah lagi
  (inner-train/inner-val, `random_state=seed`); latih 3 model di inner-train, checkpoint di inner-val,
  prediksi fold yang ditahan → `conf_oof [n_train, 3]`. `check_oof_provenance` memastikan tiap indeks
  train diprediksi tepat sekali dan indeks optimizer/seleksi/prediksi disjoint & ⊆ train. Confidence
  **val** diambil dari model **Full**. Menulis
  `data/processed/<run_id>/router/seed<s>/confidences.npz` (+ label router train/val, pred val).
- **`select` (T5/T6).** `_featurizer_candidates`/`_head_candidates` dari config; fit tiap featurizer
  di train, cache posterior; `run_selection` + `permutation_null`. Menulis
  `results/<run_id>/router_selection/seed<s>.json`, `router_model/seed<s>/{featurizer.pkl,router.pt}`.
  `selected` menyimpan `featurizer`/`head` generik **plus** kunci gaya lama `gmm`/`router`.
- **`test` (T7).** Satu-satunya tahap yang membaca `ctx.split.test`. Memuat checkpoint Full (arsitektur
  dari `load_method_configs`), menghitung `global`, `dynamic` (pilih prediksi model per sampel),
  `majority_router`, `random_router`, `oracle`, `router_acc`, `routing_counts`, dan `mcnemar_vs_best_global`
  (Global terbaik dipilih di val). Menulis `results/<run_id>/gmm_router/seed<s>.json`.
- **`summary`.** `summarize` membaca hasil T7 terverifikasi → mean ± std antar seed + `result_files`
  (hash) → `results/<dataset_id>/gmm_router_summary.json`.

### Seam BYOE

- `context_from_arrays(cfg, data, *, split=None, split_params=None, base=...)` membangun `Context`
  tanpa loader Amazon (dipakai notebook & `run_byoe.py`); split dibuat atau diverifikasi di
  `base/processed/<dataset_id>/split.json`.
- `run_dev(ctx, seeds)` = `full+oof+select`; `run_test(ctx, seeds)` = `test`. Notebook memanggil ini
  agar tipis.

## 8. Artefak & anti-kebocoran

```
base/ (= paths[kind] relatif ke base)
  processed/<dataset_id>/split.json                       # split + source_row + fingerprint
  processed/<run_id>/router/seed<s>/confidences.npz       # OOF + val (T4)
  processed/<run_id>/router_model/seed<s>/{featurizer.pkl,router.pt}
  results/<run_id>/{full_val,training_selection,router_selection,gmm_router}/*.json
  results/<dataset_id>/gmm_router_summary.json
  checkpoints/<run_id>/full/<method>_seed<s>.pt
  hasil/<run_id>/manifest.json                            # identity + files + inputs (hash)
```

Aturan kebocoran yang ditegakkan kode: scaler/PCA/GMM fit di train; label router train dari OOF;
seleksi (training & router) di val; test dievaluasi sekali; `context_from_arrays`/`amazon.prepare`
tidak membaca test.

## 9. Entry point

- CLI: `python -m adaptive_fusion.experiments.gmm_router {full|oof|select|test|dev|summary} --config ... [--seed N] [--run-id R]`.
- `make`: `router-dev`, `router-test` (+ varian `-full`, `-clothing`, `-electronics`); `paper-results`.
- Notebook: `notebooks/dataset_agnostic_gmm_router.ipynb` (thin driver).
- BYOE CLI: `python scripts/run_byoe.py --config configs/byoe/<dataset>.yaml [--base ...] [--quick]`.

## 10. Menambah dataset

- **BYOE (paling mudah).** Siapkan `{modalitas: .npy/.npz}` + label (`.npy`/CSV). Buat
  `configs/byoe/<nama>.yaml` (fitur, label, split opsional, blok `experiment`), lalu
  `python scripts/run_byoe.py --config configs/byoe/<nama>.yaml`. Tidak perlu mengubah kode.
- **Amazon-style.** Tambah `configs/data/<id>.yaml` (DataConfig) + `configs/experiments/<id>.yaml`
  (dengan `data_config`), lalu `make router-dev`/`router-test` dengan `DATA_CONFIG`/`EXP_CONFIG`.

## 11. Menambah komponen

- **Metode fusion**: subkelas `FusionModule` + `@register_fusion` di `fusion/`; pastikan lolos
  `tests/test_fusion_contract.py`; pakai lewat config `methods` (urutan = tie-break).
- **Sinyal routing**: subkelas `RouterFeaturizer` (`fit`/`transform`/`n_features`/`grid`), daftarkan
  `@register_featurizer("nama")`, pilih lewat `router.featurizers`. Data `opts` diambil dari blok
  config bernama sama.
- **Head router**: `register_head(name, grid=..., train=..., build=..., spec_from_dict=...)`;
  head mengeluarkan logit `[n, n_methods]` (diprediksi `argmax`).

## 12. Tes

`tests/` : `test_fusion_contract` (kontrak operator), `test_train`, `test_router` (GMM/MLP/seleksi/
permutasi), `test_gmm_router_pipeline` (end-to-end sintetis, terminus/isolasi/lock), `data/test_amazon`,
`data/test_generic` (BYOE loader + split kolom), `test_context_arrays`, `test_training_search`,
`test_router_registry`, `test_notebook_dataset_agnostic`, `test_notebook_parity`, `test_artifacts`,
`test_paper_results`. Jalankan `make test`; gaya `make lint`.

## 13. Jebakan umum

- **`run_id` berubah bila kode berubah** (`code_fingerprint` = hash semua `*.py` paket). Refactor apa
  pun meng-*orphan* hasil lama; jalankan ulang. Ini disengaja.
- **`cross_attn` query default = sumber pertama alfabetis**; untuk dataset seperti MOSEI set
  `training.cross_attn_query_source` eksplisit, dan pastikan training search meneruskannya (kandidat
  diturunkan dari `cfg.training`).
- **Jangan mengubah test agar lolos.** Tes yang dilemahkan = hasil tidak dipercaya (`AGENTS.md`).
- **Windows**: `fcntl` tidak ada → lock memakai `msvcrt` (sudah ditangani). Tes inode/flock khusus
  POSIX dilewati.
- **Folder besar** (`data/raw`, `data/processed`, `checkpoints`, `runs`, `datasets`) tidak di-commit.
