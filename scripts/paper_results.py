"""Rekap hasil untuk paper: gabungkan ``gmm_router_summary.json`` lintas dataset.

Hanya dataset yang sudah punya hasil T7 (test). Angka selalu dibaca dari file hasil
(aturan 6 ``AGENTS.md``), bukan diketik manual. Menulis ``results/paper_results.csv`` dan
``results/paper_results.md``.

Pakai::

    python scripts/paper_results.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# (label, path ringkasan) — hanya dataset yang sudah dijalankan sampai T7.
DEFAULT_DATASETS = [
    ("Clothing 85k", "results/clothing_85k/gmm_router_summary.json"),
    ("Electronics 85k", "results/electronics_85k/gmm_router_summary.json"),
    ("MOSEI", "results/mosei/gmm_router_summary.json"),
]

ORDER = [
    "global_mean",
    "global_concat",
    "global_cross_attn",
    "best_global_by_val",
    "dynamic",
    "majority_router",
    "random_router",
    "oracle",
]
LABELS = {
    "global_mean": "Global mean",
    "global_concat": "Global concat",
    "global_cross_attn": "Global cross_attn",
    "best_global_by_val": "Global terbaik (by val)",
    "dynamic": "**Dynamic (GMM+MLP)**",
    "majority_router": "Router mayoritas",
    "random_router": "Router acak",
    "oracle": "Oracle (batas atas)",
}
METRICS = ["accuracy", "f1", "roc_auc"]
METRIC_HEADERS = {"accuracy": "Accuracy", "f1": "F1 (positif)", "roc_auc": "ROC-AUC"}

# Penjelasan singkat untuk penulis paper (bukan angka; tidak dihitung dari file).
GLOSSARY = [
    ("Accuracy", "proporsi prediksi benar pada test set."),
    ("F1 (kelas positif)", "harmonic mean precision dan recall kelas positif."),
    ("ROC-AUC", "kualitas ranking probabilitas; 0.5 = acak, 1.0 = sempurna."),
    ("Global Fusion", "satu operator fusion untuk semua sampel (baseline)."),
    ("mean / concat / cross_attn", "tiga operator penggabungan modalitas."),
    ("cross_attn", "query = satu modalitas, key/value = sisanya."),
    ("Global terbaik (by val)", "operator global paling akurat di val (dipilih di val)."),
    ("Dynamic Fusion (GMM+MLP)", "metode usulan: router memilih operator per sampel."),
    ("GMM", "Gaussian Mixture Model; posterior cluster jadi sinyal routing."),
    ("MLP router", "jaringan kecil: sinyal routing -> pilihan operator."),
    ("Label router (OOF)", "target router: operator dengan P(kelas benar) tertinggi."),
    ("OOF (out-of-fold)", "prediksi model yang tak melihat sampel itu saat latih."),
    ("Router mayoritas", "baseline: selalu pilih operator terbanyak."),
    ("Router acak", "baseline: pilih operator acak per sampel."),
    ("Oracle", "batas atas: pilih operator yang benar bila ada (pakai label test)."),
    ("Oracle gap", "oracle - akurasi baris = ruang perbaikan teoretis."),
    ("Dynamic - Global terbaik", "selisih akurasi; positif = Dynamic menang."),
    ("McNemar", "uji pasangan pada sampel yang tidak sepakat; p kecil = beda."),
    ("b / c (McNemar)", "b = benar di Dynamic salah di Global; c = sebaliknya."),
    ("seed", "nomor inisialisasi acak; 3 seed -> mean ± std."),
    ("mean ± std", "rata-rata dan simpangan baku antar seed (stabilitas)."),
    ("Kontrol permutasi", "uji null: acak label router lalu ulangi seleksi."),
    ("val / test", "val untuk memilih; test dievaluasi sekali di akhir."),
]


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text())


def cell(summary: dict, row: str, metric: str) -> tuple[float, float] | None:
    entry = summary.get("table", {}).get(row, {}).get(metric)
    if entry is None:
        return None
    return entry["mean"], entry["std"]


def _fmt(value: tuple[float, float] | None) -> str:
    if value is None:
        return "–"
    mean, std = value
    return f"{mean:.4f} ± {std:.4f}"


def _fmt_md(value: tuple[float, float] | None) -> str:
    if value is None:
        return "–"
    mean, std = value
    return f"{mean:.4f} ± {std:.4f}"


def build_rows(datasets: list[tuple[str, Path]]) -> list[dict]:
    rows: list[dict] = []
    for label, path in datasets:
        summary = load_summary(path)
        for row in ORDER:
            for metric in METRICS:
                value = cell(summary, row, metric)
                if value is None:
                    continue
                rows.append(
                    {
                        "dataset": label,
                        "dataset_id": summary.get("dataset_id"),
                        "row": row,
                        "metric": metric,
                        "mean": value[0],
                        "std": value[1],
                    }
                )
    return rows


def markdown(datasets: list[tuple[str, Path]]) -> str:
    summaries = [(label, load_summary(path)) for label, path in datasets]
    labels = [label for label, _ in summaries]
    lines: list[str] = []
    lines.append("# Ringkasan hasil (paper)\n")
    lines.append(
        "Dibuat otomatis oleh `scripts/paper_results.py` dari "
        "`gmm_router_summary.json` tiap dataset (aturan 6 `AGENTS.md`).\n"
    )
    lines.append("## Cara membaca\n")
    lines.append(
        "Baris **Global ...** = baseline (satu operator untuk semua sampel); baris **Dynamic** = "
        "metode usulan (router per sampel). Pertanyaan utama: apakah Dynamic mengalahkan "
        "**Global terbaik (by val)** dan mendekati **Oracle**, dan apakah ia berbeda dari "
        "**router mayoritas** (kalau sama, router tidak belajar apa-apa). Semua angka dihitung "
        "pada test set, dilaporkan sebagai mean ± std antar 3 seed.\n"
    )
    lines.append("## Istilah\n")
    lines.append("| Istilah | Arti |")
    lines.append("|---|---|")
    for term, meaning in GLOSSARY:
        lines.append(f"| {term} | {meaning} |")
    lines.append("")

    for metric in METRICS:
        lines.append(f"## {METRIC_HEADERS[metric]} (test, mean ± std antar 3 seed)\n")
        header = "| Baris | " + " | ".join(labels) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(labels) + 1))
        for row in ORDER:
            cells = []
            for _, summary in summaries:
                cells.append(_fmt_md(cell(summary, row, metric)))
            if all(c == "–" for c in cells):
                continue
            lines.append(f"| {LABELS[row]} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## Dynamic − Global terbaik (accuracy)\n")
    lines.append("| Dataset | mean ± std | per seed |")
    lines.append("|---|---|---|")
    for label, summary in summaries:
        diff = summary.get("dynamic_minus_best_global_accuracy", {})
        per_seed = ", ".join(f"{v:+.4f}" for v in diff.get("per_seed", []))
        mean = diff.get("mean", 0.0)
        std = diff.get("std", 0.0)
        lines.append(f"| {label} | {mean:+.4f} ± {std:.4f} | {per_seed} |")
    lines.append("")

    lines.append("## Oracle gap (oracle − dynamic / oracle − global terbaik)\n")
    lines.append("| Dataset | oracle − dynamic | oracle − global terbaik (val) |")
    lines.append("|---|---|---|")
    for label, summary in summaries:
        oracle = cell(summary, "oracle", "accuracy")
        dynamic = cell(summary, "dynamic", "accuracy")
        best = cell(summary, "best_global_by_val", "accuracy")
        gap_dyn = f"{oracle[0] - dynamic[0]:+.4f}" if oracle and dynamic else "–"
        gap_best = f"{oracle[0] - best[0]:+.4f}" if oracle and best else "–"
        lines.append(f"| {label} | {gap_dyn} | {gap_best} |")
    lines.append("")

    lines.append("## McNemar (Dynamic vs Global terbaik, per seed)\n")
    lines.append("| Dataset | per seed (b / c / p) |")
    lines.append("|---|---|")
    for label, summary in summaries:
        mcn = summary.get("mcnemar_vs_best_global", {})
        parts = [
            f"{seed}: {res['b']}/{res['c']}/{res['p_value']:.3f} ({res['best_global_by_val']})"
            for seed, res in sorted(mcn.items(), key=lambda kv: int(kv[0]))
        ]
        lines.append(f"| {label} | " + "; ".join(parts) + " |")
    lines.append("")
    lines.append(
        "b = benar di Dynamic tetapi salah di Global terbaik; c = kebalikannya. "
        "p dari uji binomial exact dua sisi.\n"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    datasets = [(label, Path(path)) for label, path in DEFAULT_DATASETS]
    missing = [str(p) for _, p in datasets if not p.exists()]
    if missing:
        raise FileNotFoundError(f"ringkasan tidak ditemukan: {missing}")

    rows = build_rows(datasets)
    csv_path = args.out_dir / "paper_results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["dataset", "dataset_id", "row", "metric", "mean", "std"]
        )
        writer.writeheader()
        writer.writerows(rows)

    md = markdown(datasets)
    md_path = args.out_dir / "paper_results.md"
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nCSV  -> {csv_path}\nMarkdown -> {md_path}")


if __name__ == "__main__":
    main()
