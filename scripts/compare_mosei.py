"""Bandingkan hasil MOSEI kita (alur BYOE) dengan proyek conditional fusion (P4).

Angka selalu dibaca dari file hasil, bukan diketik manual (aturan 6 AGENTS.md).

Contoh::

    python scripts/compare_mosei.py --ours results/mosei/gmm_router_summary.json
    python scripts/compare_mosei.py --ours results/mosei/gmm_router_summary.json \
        --theirs /content/drive/.../Dataset/mosei/cond_ablation.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# baris ringkasan kita -> (kunci tabel, metrik)
OURS = [
    ("dynamic", "dynamic"),
    ("r2_soft", None),  # tidak ada di skema kita
    ("r3_hard", None),
    ("global_mean", "global_mean"),
    ("global_concat", "global_concat"),
    ("global_cross_attn", "global_cross_attn"),
    ("best_global_by_val", "best_global_by_val"),
    ("majority_router", "majority_router"),
    ("random_router", "random_router"),
    ("oracle", "oracle"),
]

# nama metode di cond_ablation.csv -> kunci kita
THEIRS = {
    "GlobalMean": "global_mean",
    "GlobalConcat": "global_concat",
    "GlobalCrossAttn": "global_cross_attn",
    "BestSingle": "best_single",
    "Oracle": "oracle",
    "R2_soft": "r2_soft",
    "R3_hard": "r3_hard",
}

ORDER = [
    "dynamic",
    "r2_soft",
    "r3_hard",
    "global_mean",
    "global_concat",
    "global_cross_attn",
    "best_global_by_val",
    "best_single",
    "majority_router",
    "random_router",
    "oracle",
]


def load_ours(path: Path) -> tuple[dict[str, tuple[float, float]], dict]:
    data = json.loads(path.read_text())
    table = data["table"]
    rows: dict[str, tuple[float, float]] = {}
    for key, ours_key in OURS:
        if ours_key and ours_key in table and "accuracy" in table[ours_key]:
            acc = table[ours_key]["accuracy"]
            rows[key] = (acc["mean"], acc["std"])
    meta = {
        "dataset_id": data.get("dataset_id"),
        "seeds": data.get("seeds"),
        "best_global_by_val": data.get("best_global_by_val"),
        "dynamic_minus_best_global": data.get("dynamic_minus_best_global_accuracy"),
        "mcnemar": data.get("mcnemar_vs_best_global"),
        "routing_counts": data.get("routing_counts"),
        "router_acc": table.get("router", {}).get("router_acc"),
    }
    return rows, meta


def load_theirs(path: Path) -> dict[str, tuple[float, float | None]]:
    rows: dict[str, tuple[float, float | None]] = {}
    with path.open(newline="") as handle:
        for record in csv.DictReader(handle):
            name = record.get("method")
            if name in THEIRS and record.get("accuracy_mean"):
                std = record.get("accuracy_std")
                rows[THEIRS[name]] = (
                    float(record["accuracy_mean"]),
                    float(std) if std and std.lower() != "nan" else None,
                )
    return rows


def _fmt(value: tuple[float, float | None] | None) -> str:
    if value is None:
        return "-"
    mean, std = value
    return f"{mean:.4f}" + (f" ± {std:.4f}" if std is not None else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ours", type=Path, default=Path("results/mosei/gmm_router_summary.json"))
    parser.add_argument("--theirs", type=Path, default=None, help="cond_ablation.csv (opsional)")
    args = parser.parse_args()

    ours, meta = load_ours(args.ours)
    theirs = load_theirs(args.theirs) if args.theirs else {}

    print(f"{'baris':22s} {'kita (MOSEI)':>22s} {'conditional':>14s}")
    for key in ORDER:
        if key in ours or key in theirs:
            print(f"{key:22s} {_fmt(ours.get(key)):>22s} {_fmt(theirs.get(key)):>14s}")

    print(f"\ndataset: {meta['dataset_id']} | seeds: {meta['seeds']}")
    print("best_global_by_val:", meta["best_global_by_val"])
    diff = meta["dynamic_minus_best_global"] or {}
    print(
        "dynamic - best_global (accuracy): "
        f"{diff.get('mean'):+.4f} ± {diff.get('std'):.4f} | per seed {diff.get('per_seed')}"
    )
    print("McNemar vs best_global:")
    for seed, res in (meta["mcnemar"] or {}).items():
        print(
            f"  seed {seed}: b={res['b']} c={res['c']} p={res['p_value']:.3f} "
            f"({res['best_global_by_val']})"
        )
    print("router_acc:", meta["router_acc"])
    print("routing_counts:", meta["routing_counts"])


if __name__ == "__main__":
    main()
