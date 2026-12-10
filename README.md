# adaptive-fusion

Riset **metode fusion** untuk klasifikasi multimodal. Pertanyaan: apakah memilih operator fusion
**per sampel** (*Dynamic Fusion*, lewat GMM router) mengalahkan **satu** operator untuk semua sampel
(*Global Fusion*)? Kodenya dibangun dengan bantuan AI (Claude Code) dan dikerjakan bersama tim dalam
5 fase.

- Alur & intuisi keputusan: [`docs/alur-proyek.md`](docs/alur-proyek.md)
- Panduan teknis (implementasi): [`docs/implementasi.md`](docs/implementasi.md)
- Spesifikasi GMM router + tugas T1–T7: [`docs/spec-gmm-router.md`](docs/spec-gmm-router.md)
- Hasil eksperimen: [`docs/eksperimen/`](docs/eksperimen/) dan [`results/paper_results.md`](results/paper_results.md)

---

## Cara Pakai (Langkah demi Langkah)

### 1. Siapkan komputer (sekali saja)

Yang dibutuhkan:
- Python 3.11 atau lebih baru
- Git
- [Claude Code](https://code.claude.com/docs) (atau agen AI lain seperti Codex/Cursor)

Lalu jalankan di terminal:

```bash
git clone <url-repo-ini>
cd adaptive-fusion
make setup     # install semua yang dibutuhkan
make test      # cek apakah semua berjalan normal (harus "passed")
```

> Tidak punya GPU? Install PyTorch versi CPU dulu sebelum `make setup`:
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`

### 2. Tulis ide riset kamu

Buka **[`docs/ide.md`](docs/ide.md)** dan tulis ide kamu dengan bebas: ide metode, dataset, paper, atau pertanyaan. Tidak perlu rapi.

Di Fase 0, AI akan membaca file ini dan membantu menyusunnya menjadi **piagam riset** (`docs/research-charter.md`) yang lebih terstruktur.

### 3. Buka Claude Code

```bash
claude
```

Setelah terbuka, AI otomatis membaca aturan proyek (`AGENTS.md`). Kamu tinggal mengetik perintah fase.

### 4. Kerjakan fase satu per satu

Ketik perintah di bawah ini di dalam Claude Code, **berurutan**:

| Fase | Ketik ini | Apa yang terjadi |
|---|---|---|
| **0. Setup** | `/fase-0-setup` | AI membantu tim mengisi **piagam riset**: pertanyaan, dataset, metrik, baseline. AI hanya memberi usulan; tim yang memutuskan. |
| **1. Data** | `/fase-1-data` | AI menyiapkan dataset: unduh, preprocessing, split train/val/test, dan tes data. |
| **2. Ngoding** | `/fase-2-koding implementasi gated fusion` | AI menulis kode untuk **satu tugas**, lalu AI lain (`reviewer`) memeriksanya. Ulangi untuk tugas berikutnya. |
| **3. Validasi** | `/fase-3-validasi` | AI memeriksa seluruh kode: mencari bug, kebocoran data, dan menjalankan sanity check. |
| **4. Eksekusi** | `/fase-4-eksekusi EXP-001` | AI menjalankan eksperimen, merekap hasil, dan mengecek bahwa angka di laporan cocok dengan hasil asli. |

**Kapan pindah ke fase berikutnya?** Buka checklist fase itu di [`docs/phases/`](docs/phases/). Jika semua sudah dicentang dan tim setuju, lanjut ke fase berikutnya.

### 5. Simpan pekerjaan dan minta review tim

Setiap selesai satu tugas:

```bash
git checkout -b fase-2/gated-fusion     # buat branch baru (format: fase-N/nama-tugas)
git add .
git commit -m "Tambah gated fusion"
git push -u origin fase-2/gated-fusion
```

Lalu buat **Pull Request** di GitHub. Tulis di deskripsinya bagian mana yang dibuat AI, supaya anggota tim lain tahu apa yang perlu diperiksa.

---

## Menjalankan dengan Embedding Sendiri (BYOE)

Alur yang sama bisa dijalankan pada dataset apa pun yang sudah punya **embedding siap pakai**
(*bring-your-own-embeddings*), tidak harus Amazon. Sediakan per modalitas `.npy`/`.npz` + label
(`.npy` atau kolom CSV), lalu pilih:

- **Notebook** (interaktif): [`notebooks/dataset_agnostic_gmm_router.ipynb`](notebooks/dataset_agnostic_gmm_router.ipynb)
  — cell config → ingest → split → dev (train/val) → test → tampilan.
- **CLI**: [`scripts/run_byoe.py`](scripts/run_byoe.py) dengan config di [`configs/byoe/`](configs/byoe/):

  ```bash
  python scripts/run_byoe.py --config configs/byoe/mosei.yaml            # dev + test + rekap
  python scripts/run_byoe.py --config configs/byoe/mosei.yaml --stage dev  # train/val saja
  python scripts/run_byoe.py --config configs/byoe/mosei.yaml --quick     # smoke: 1 seed, kecil
  ```

Config menentukan: `features` (path per modalitas; `.npz` pakai `key`), `labels` (path + `column` +
`min_rating` untuk ambang biner), `split` opsional (kolom `train`/`val`/`test` resmi dataset), dan blok
`experiment` (`methods`, `seeds`, `training`, `gmm`, `router`, `permutation`, `search` opsional).

Output ditulis ke `base` (dari config atau `--base`): `processed/` (split), `results/` (hasil + rekap),
`checkpoints/`. **Hanya tahap `test` yang menyentuh test set.** Detail + contoh MOSEI:
[`docs/notebook-dataset-agnostic.md`](docs/notebook-dataset-agnostic.md).

### Contoh di Google Colab

Data (embedding/label) dibaca dari Google Drive; artefak run ditulis ke Drive agar persisten. Contoh
config: [`configs/byoe/mosei_colab.yaml`](configs/byoe/mosei_colab.yaml) (sunting path-nya sesuai Drive kamu).

```python
# 1. Ambil kode (repo sudah di-push)
!git clone https://github.com/satyaba/adaptive-fusion /content/adaptive-fusion
%cd /content/adaptive-fusion
!pip install -e .                     # torch/sklearn/pandas sudah ada di Colab

# 2. Mount Google Drive (data ada di sana)
from google.colab import drive
drive.mount('/content/drive')

# 3. Jalankan: dev (train/val) + test + rekap; output ke Drive
!python scripts/run_byoe.py --config configs/byoe/mosei_colab.yaml
```

Ganti path di `configs/byoe/mosei_colab.yaml` (`features` / `labels` / `split` / `base`) sesuai lokasi
Drive. Hasil akhir: `<base>/results/<dataset_id>/gmm_router_summary.json`. Tambahkan `--quick` untuk
smoke test cepat, atau `--base /content/drive/.../folder_lain` untuk mengarahkan output ke tempat lain.

---

## Tips Supaya Hasil AI Bagus

1. **Isi piagam riset dengan lengkap dulu.** AI bekerja jauh lebih baik jika tahu tujuan risetnya.
2. **Beri tugas kecil.** Contoh yang baik: `/fase-2-koding buat encoder untuk data citra`. Contoh yang buruk: "buatkan semua kodenya".
3. **Selalu jalankan `make test`** setelah AI mengubah kode.
4. **Jangan langsung percaya.** Baca ringkasan dari `reviewer` dan cek sendiri bagian yang penting.
5. **Jika AI terus mengulang kesalahan yang sama**, tambahkan aturan baru di `AGENTS.md`.

---

## Perintah yang Sering Dipakai

| Perintah | Fungsi |
|---|---|
| `make setup` | Install semua kebutuhan |
| `make test` | Jalankan semua tes |
| `make lint` | Cek kerapian kode |
| `make data` | Ekstrak artefak notebook (`datasets/amazon_review_2023-*.zip`) ke `data/raw/` dan buat split |
| `make router-dev` | GMM router tahap T3–T6 (train/val saja) untuk semua seed |
| `make router-test` | GMM router T7 + rekap. **Menyentuh test set**; jalankan sekali setelah kode lolos inspeksi |
| `make data-full` | Dataset penuh: semua 84.949 review Appliances bergambar → unduh gambar + encode DINOv2/BGE (butuh GPU, internet, `pip install -e ".[features]"`) |
| `make router-dev-full` / `make router-test-full` | Sama seperti di atas, untuk dataset penuh |
| `python scripts/run_byoe.py --config configs/byoe/<x>.yaml` | Alur BYOE (embedding sendiri): dev + test + rekap; tambah `--stage dev` atau `--quick` |
| `make paper-results` | Rekap tabel hasil paper (Clothing/Electronics/MOSEI) dari `results/` |

GPU NVIDIA seri RTX 50 butuh PyTorch CUDA 12.8:
`pip install torch --index-url https://download.pytorch.org/whl/cu128` sebelum `make setup`.

---

## Isi Folder

```
AGENTS.md, CLAUDE.md       aturan untuk AI (jangan dihapus)
.claude/agents/            2 asisten AI: coder (menulis kode) & reviewer (memeriksa)
.claude/skills/            perintah /fase-0 sampai /fase-4
docs/ide.md                tempat menulis ide bebas
docs/research-charter.md   piagam riset (diisi di Fase 0)
docs/phases/               langkah & checklist tiap fase
docs/eksperimen/           catatan tiap eksperimen (Fase 4)
docs/konteks-notebook.md   ringkasan notebook Fase 1 (data, 3 fusion, analisis per-sampel)
docs/alur-proyek.md        alur proyek versi sederhana + intuisi keputusan penting
docs/implementasi.md       panduan teknis: modul, tahap, artefak, cara menambah komponen
docs/spec-gmm-router.md    spesifikasi GMM router + tugas T1–T7 (/gmm-router T<n>)
docs/SOURCES.md            sumber rujukan template ini
configs/                   pengaturan data & eksperimen
configs/byoe/              config dataset BYOE (embedding sendiri; mis. mosei.yaml, mosei_colab.yaml)
scripts/                   runner BYOE (run_byoe.py) + rekap paper (paper_results.py)
notebooks/                 notebook dataset-agnostik (BYOE): notebooks/dataset_agnostic_gmm_router.ipynb
data/raw/                  data asli (jangan diubah, tidak masuk git)
data/processed/            data hasil olahan (tidak masuk git)
src/adaptive_fusion/       kode program
tests/                     tes otomatis
results/                   hasil eksperimen
```

---

## Pertanyaan Umum

**Saya tidak pakai Claude Code. Apakah bisa?**
Bisa. Minta agen AI kamu membaca `AGENTS.md` dan file fase di `docs/phases/phase-N.md`, lalu ikuti langkahnya.

**Bagaimana cara anggota tim lain mendapatkan datasetnya?**
Data tidak disimpan di git karena ukurannya besar. Cara mendapatkannya (link drive/bucket) dicatat di Fase 1.

**Bagaimana cara menambah metode fusion baru?**
Minta AI dengan `/fase-2-koding implementasi <nama metode>`. Metode baru otomatis dites oleh `tests/test_fusion_contract.py`.

**Tes gagal setelah AI mengubah kode, bagaimana?**
Minta AI memperbaiki kodenya, **bukan tesnya**. Tes yang dilemahkan supaya lolos membuat hasil riset tidak bisa dipercaya.
