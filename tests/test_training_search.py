"""Tes training-hyperparameter search (P1): grid TrainConfig dipilih di val, dibekukan, dipakai
oo f/test agar arsitektur model saat memuat checkpoint cocok."""

from __future__ import annotations

import json

import numpy as np

from adaptive_fusion.data.base import dataset_from_arrays
from adaptive_fusion.experiments.gmm_router import (
    ExperimentConfig,
    _training_search_candidates,
    context_from_arrays,
    stage_full,
    stage_oof,
    stage_select,
    stage_test,
    summarize,
)
from adaptive_fusion.utils.artifacts import manifest_path, read_manifest

TRAINING = {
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
}
SEARCH_CFG = {
    "methods": ["mean", "concat", "cross_attn"],
    "seeds": [1],
    "device": "cpu",
    "paths": {"processed": "processed", "results": "results", "checkpoints": "checkpoints"},
    "training": TRAINING,
    "search": {
        "training": {
            "criterion": "val_loss",
            "fixed": TRAINING,
            "grid": [{"hidden": 4}, {"hidden": 16}],
        }
    },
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


def synthetic(n: int = 120):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n).astype(np.int64)
    features = {
        "image": (rng.normal(size=(n, 5)) + y[:, None]).astype(np.float32),
        "text": rng.normal(size=(n, 4)).astype(np.float32),
        "title": (rng.normal(size=(n, 3)) - y[:, None]).astype(np.float32),
    }
    return dataset_from_arrays("synthetic", features, y)


def test_candidates_merge_fixed_and_grid():
    cfg = ExperimentConfig.from_dict(SEARCH_CFG)
    cands = _training_search_candidates(cfg)
    assert [c.hidden for c in cands] == [4, 16]
    assert cands[0].epochs == TRAINING["epochs"]  # dari fixed
    assert cands[0].d_branch == TRAINING["d_branch"]


def test_grid_change_changes_full_run_id(tmp_path):
    data = synthetic()
    changed = json.loads(json.dumps(SEARCH_CFG))
    changed["search"]["training"]["grid"] = [{"hidden": 4}, {"hidden": 8}, {"hidden": 16}]
    ctx1 = context_from_arrays(ExperimentConfig.from_dict(SEARCH_CFG), data, base=tmp_path)
    ctx2 = context_from_arrays(ExperimentConfig.from_dict(changed), data, base=tmp_path)
    assert ctx1.identity("full", 1)["run_id"] != ctx2.identity("full", 1)["run_id"]
    # oof mengikuti karena upstream full berbeda
    assert ctx1.identity("oof", 1)["run_id"] != ctx2.identity("oof", 1)["run_id"]


def test_training_search_selects_on_val_and_freezes(tmp_path):
    data = synthetic()
    cfg = ExperimentConfig.from_dict(SEARCH_CFG)
    ctx = context_from_arrays(cfg, data, base=tmp_path)
    stage_full(ctx, 1)
    manifest = read_manifest(ctx.run_dir(ctx.identity("full", 1)))
    payload = json.loads(
        manifest_path(manifest, "files", "training_selection", ctx.base).read_text()
    )
    assert set(payload["selection"]) == set(cfg.methods)
    assert payload["search"]["criterion"] == "val_loss"
    assert len(payload["table"]) == len(cfg.methods) * 2
    for method in cfg.methods:
        rows = [r for r in payload["table"] if r["method"] == method]
        best = min(rows, key=lambda r: r["val_loss"])
        assert payload["selection"][method]["hidden"] == best["candidate"]["hidden"]
        # checkpoint metode itu memakai arsitektur terpilih
        val = json.loads(
            manifest_path(manifest, "files", f"val_{method}", ctx.base).read_text()
        )
        assert val["training_config"]["hidden"] == payload["selection"][method]["hidden"]


def test_search_pipeline_runs_to_summary(tmp_path):
    """Pilihan hidden (4/16) berbeda dari training.hidden (8): oof/test harus memuat checkpoint
    dengan arsitektur terpilih, bukan cfg.training."""
    data = synthetic()
    cfg = ExperimentConfig.from_dict(SEARCH_CFG)
    ctx = context_from_arrays(cfg, data, base=tmp_path)
    for seed in cfg.seeds:
        stage_full(ctx, seed)
        stage_oof(ctx, seed)
        stage_select(ctx, seed)
    for seed in cfg.seeds:
        stage_test(ctx, seed)
    summary = summarize(ctx, cfg.seeds)
    assert "dynamic" in summary["table"]
    assert "best_global_by_val" in summary
