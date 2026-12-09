"""Tes notebook dataset-agnostik (P3): struktur .ipynb valid + alur run_dev/run_test pada data
sintetis (persis fungsi yang dipanggil notebook)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from adaptive_fusion.data.base import dataset_from_arrays
from adaptive_fusion.experiments.gmm_router import (
    ExperimentConfig,
    context_from_arrays,
    run_dev,
    run_test,
    summarize,
)

NOTEBOOK = (
    Path(__file__).resolve().parents[1] / "notebooks" / "dataset_agnostic_gmm_router.ipynb"
)

TINY = {
    "methods": ["mean", "concat", "cross_attn"],
    "seeds": [1],
    "device": "cpu",
    "paths": {"processed": "processed", "results": "results", "checkpoints": "checkpoints"},
    "training": {
        "d_branch": 8,
        "d_fusion": 8,
        "hidden": 8,
        "dropout": 0.0,
        "n_heads": 2,
        "batch_size": 32,
        "epochs": 5,
        "lr": 0.01,
        "weight_decay": 0.0,
        "patience": 5,
        "cross_attn_query_source": "text",
    },
    "search": {"training": {"criterion": "val_loss", "grid": [{"hidden": 4}, {"hidden": 16}]}},
    "oof": {"n_folds": 2, "inner_val_size": 0.25},
    "gmm": {
        "pca_dims": [3],
        "n_components": [1, 2],
        "covariance_types": ["diag"],
        "full_max_pca_dim": 3,
        "n_init": 1,
        "max_iter": 20,
        "reg_covar": 1.0e-4,
    },
    "router": {
        "featurizers": ["gmm"],
        "heads": ["mlp"],
        "hidden": [8],
        "class_weight": ["none"],
        "dropout": 0.0,
        "lr": 0.05,
        "weight_decay": 0.0,
        "max_epochs": 10,
        "patience": 5,
    },
    "permutation": {"n_permutations": 1},
    "evaluation": {"random_router_stream": 7},
}


def test_notebook_is_valid_and_references_the_flow():
    nb = json.loads(NOTEBOOK.read_text())
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code_cells, "notebook tidak punya cell code"
    joined = ""
    for cell in code_cells:
        source = "".join(cell["source"])
        ast.parse(source)  # sintaks Python valid
        joined += source
    for token in (
        "load_embeddings_dataset",
        "context_from_arrays",
        "run_dev",
        "run_test",
        "summarize",
    ):
        assert token in joined, f"notebook tidak memakai {token}"


def test_notebook_flow_runs_on_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    n = 120
    y = rng.integers(0, 2, n).astype(np.int64)
    features = {
        "text": (rng.normal(size=(n, 5)) + y[:, None]).astype(np.float32),
        "audio": rng.normal(size=(n, 4)).astype(np.float32),
        "visual": (rng.normal(size=(n, 3)) - y[:, None]).astype(np.float32),
    }
    data = dataset_from_arrays("nb_demo", features, y)
    cfg = ExperimentConfig.from_dict(TINY)
    ctx = context_from_arrays(cfg, data, base=tmp_path)

    run_dev(ctx, list(cfg.seeds))  # train/val saja
    run_test(ctx, list(cfg.seeds))  # test (sekali)
    summary = summarize(ctx, list(cfg.seeds))

    assert "dynamic" in summary["table"]
    assert "best_global_by_val" in summary
    assert summary["table"]["dynamic"]["accuracy"]["per_seed"][0] >= 0.0
