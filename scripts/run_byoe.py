"""Runner BYOE (bring-your-own-embeddings) untuk alur notebook dataset-agnostik, versi CLI.

Baca config YAML (data + experiment), bangun ``MultimodalData`` (+ split opsional dari kolom CSV),
lalu jalankan tahap dev (train/val) dan/atau test + rekap. Notebook
``notebooks/dataset_agnostic_gmm_router.ipynb`` memakai fungsi paket yang sama.

Pakai::

    python scripts/run_byoe.py --config configs/byoe/mosei.yaml            # dev + test
    python scripts/run_byoe.py --config configs/byoe/mosei.yaml --stage dev  # train/val saja
    python scripts/run_byoe.py --config configs/byoe/mosei.yaml --quick      # smoke (1 seed, kecil)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from adaptive_fusion.data.generic import (
    FeatureSpec,
    LabelSpec,
    load_embeddings_dataset,
    split_from_column,
)
from adaptive_fusion.experiments.gmm_router import (
    ExperimentConfig,
    context_from_arrays,
    run_dev,
    run_test,
    summarize,
)


def _feature_specs(raw: dict) -> dict[str, FeatureSpec]:
    specs: dict[str, FeatureSpec] = {}
    for name, spec in raw.items():
        if isinstance(spec, str):
            specs[name] = FeatureSpec(Path(spec))
        else:
            specs[name] = FeatureSpec(Path(spec["path"]), spec.get("key"))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--base", type=Path, default=None, help="default: config 'base' atau runs/<id>"
    )
    parser.add_argument("--seed", type=int, action="append", help="override seed di config")
    parser.add_argument("--stage", choices=["dev", "all"], default="all")
    parser.add_argument("--quick", action="store_true", help="smoke: 1 seed, epoch/grid kecil")
    args = parser.parse_args()

    raw = yaml.safe_load(args.config.read_text())
    dataset_id = raw["dataset_id"]
    base = args.base or Path(raw.get("base", f"runs/{dataset_id}"))

    data = load_embeddings_dataset(
        dataset_id,
        _feature_specs(raw["features"]),
        LabelSpec(
            Path(raw["labels"]["path"]),
            raw["labels"].get("column"),
            raw["labels"].get("min_rating"),
        ),
    )

    split = None
    split_params = None
    if raw.get("split"):
        sp = raw["split"]
        split = split_from_column(sp["path"], sp["column"], data)
        split_params = {"source": "column", "column": sp["column"]}

    experiment = dict(raw["experiment"])
    seeds = args.seed or experiment["seeds"]
    experiment["seeds"] = seeds
    if args.quick:
        experiment["seeds"] = [seeds[0]]
        experiment["training"] = {**experiment["training"], "epochs": 2, "patience": 2}
        experiment["oof"] = {"n_folds": 2, "inner_val_size": 0.25}
        experiment["gmm"] = {
            "pca_dims": [8],
            "n_components": [2, 4],
            "covariance_types": ["diag"],
            "full_max_pca_dim": 8,
            "n_init": 1,
            "max_iter": 50,
            "reg_covar": 1.0e-4,
        }
        experiment["router"] = {
            **experiment["router"],
            "hidden": [8],
            "class_weight": ["none"],
            "max_epochs": 20,
            "patience": 10,
        }
        experiment["permutation"] = {"n_permutations": 2}

    cfg = ExperimentConfig.from_dict(experiment)
    ctx = context_from_arrays(cfg, data, split=split, base=base, split_params=split_params)
    print(
        f"{data.dataset_id}: {data.n} valid, kelas {data.n_classes}, dims {data.input_dims}, "
        f"device {ctx.device}"
    )
    print(
        f"train {len(ctx.split.train)} | val {len(ctx.split.val)} | test {len(ctx.split.test)} "
        f"| seeds {list(cfg.seeds)}"
    )

    run_dev(ctx, list(cfg.seeds))
    if args.stage == "all":
        run_test(ctx, list(cfg.seeds))
        summarize(ctx, list(cfg.seeds))


if __name__ == "__main__":
    main()
