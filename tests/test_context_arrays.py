"""Tes seam ``context_from_arrays`` + ``cross_attn_query_source`` (P0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from adaptive_fusion.data.amazon import DataConfig, prepare
from adaptive_fusion.data.base import Split, dataset_from_arrays
from adaptive_fusion.experiments.gmm_router import (
    Context,
    ExperimentConfig,
    context_from_arrays,
)
from adaptive_fusion.train import TrainConfig, build_model, train_fusion_model

TINY = {
    "methods": ["mean", "concat", "cross_attn"],
    "seeds": [42],
    "device": "cpu",
    "paths": {"processed": "processed", "results": "results", "checkpoints": "checkpoints"},
    "training": {
        "d_branch": 8,
        "d_fusion": 8,
        "hidden": 8,
        "dropout": 0.0,
        "n_heads": 2,
        "batch_size": 16,
        "epochs": 3,
        "lr": 0.01,
        "weight_decay": 0.0,
        "patience": 3,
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


def write_amazon_raw(raw: Path, n: int = 60) -> None:
    rng = np.random.default_rng(0)
    raw.mkdir(parents=True)
    ratings = np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 5.0], n // 6)
    pd.DataFrame({"rating": ratings, "title": "t", "text": "x"}).to_csv(raw / "subset.csv")
    for name, dim in {"image": 6, "title": 4, "text": 5}.items():
        np.save(raw / f"{name}.npy", rng.normal(size=(n, dim)).astype(np.float32))


def test_context_from_arrays_matches_cli_identity(tmp_path):
    raw = tmp_path / "raw"
    write_amazon_raw(raw)
    data_cfg = DataConfig(
        dataset_id="synthetic",
        raw_dir=raw,
        processed_dir=tmp_path / "processed",
        subset_csv="subset.csv",
        embeddings={"image": "image.npy", "title": "title.npy", "text": "text.npy"},
    )
    data_a, split_a, sha_a = prepare(data_cfg)
    cfg = ExperimentConfig.from_dict(TINY)
    ctx_a = Context(cfg, data_a, split_a, sha_a, tmp_path)

    # Jalur array: fingerprint & split sama → identitas (run_id) harus identik.
    data_b = dataset_from_arrays(
        "synthetic",
        data_a.features,
        data_a.y,
        source_row=data_a.source_row,
        source_fingerprint=data_a.source_fingerprint,
    )
    ctx_b = context_from_arrays(cfg, data_b, split=split_a, base=tmp_path / "arrays")
    assert ctx_b.split_sha256 == sha_a
    assert ctx_b.identity("full", 42)["run_id"] == ctx_a.identity("full", 42)["run_id"]


def test_context_from_arrays_makes_and_reuses_split(tmp_path):
    rng = np.random.default_rng(1)
    n = 80
    y = rng.integers(0, 2, n).astype(np.int64)
    features = {
        "image": rng.normal(size=(n, 5)).astype(np.float32),
        "text": rng.normal(size=(n, 3)).astype(np.float32),
        "title": rng.normal(size=(n, 4)).astype(np.float32),
    }
    data = dataset_from_arrays("demo", features, y)
    cfg = ExperimentConfig.from_dict(TINY)
    ctx1 = context_from_arrays(cfg, data, base=tmp_path)
    ctx2 = context_from_arrays(cfg, data, base=tmp_path)
    assert ctx1.split_sha256 == ctx2.split_sha256
    assert np.array_equal(ctx1.split.test, ctx2.split.test)
    assert (tmp_path / "processed" / "demo" / "split.json").exists()


def test_context_from_arrays_uses_external_split(tmp_path):
    rng = np.random.default_rng(3)
    n = 80
    y = rng.integers(0, 2, n).astype(np.int64)
    features = {
        "text": rng.normal(size=(n, 5)).astype(np.float32),
        "audio": rng.normal(size=(n, 4)).astype(np.float32),
        "visual": rng.normal(size=(n, 3)).astype(np.float32),
    }
    data = dataset_from_arrays("demo_ext", features, y)
    split = Split(
        train=np.arange(0, 50, dtype=np.int64),
        val=np.arange(50, 60, dtype=np.int64),
        test=np.arange(60, 80, dtype=np.int64),
    )
    cfg = ExperimentConfig.from_dict(TINY)
    ctx = context_from_arrays(
        cfg, data, split=split, split_params={"source": "official"}, base=tmp_path
    )
    np.testing.assert_array_equal(ctx.split.test, split.test)
    np.testing.assert_array_equal(ctx.split.train, split.train)


def test_cross_attn_query_source_configurable():
    dims = {"audio": 6, "text": 4, "visual": 5}
    default = build_model("cross_attn", dims, TrainConfig(d_branch=8, n_heads=2), 2)
    assert default.fusion.query_source == "audio"  # urutan alfabetis
    chosen = build_model(
        "cross_attn",
        dims,
        TrainConfig(d_branch=8, n_heads=2, cross_attn_query_source="visual"),
        2,
    )
    assert chosen.fusion.query_source == "visual"
    assert chosen.fusion.kv_sources == ["audio", "text"]


def test_train_uses_configured_query_source():
    rng = np.random.default_rng(2)
    n = 60
    y = rng.integers(0, 2, n).astype(np.int64)
    dims = {"audio": 4, "text": 3, "visual": 5}
    features = {name: rng.normal(size=(n, d)).astype(np.float32) for name, d in dims.items()}
    cfg = TrainConfig(
        d_branch=8,
        d_fusion=8,
        hidden=8,
        batch_size=16,
        epochs=3,
        lr=0.01,
        patience=3,
        n_heads=2,
        cross_attn_query_source="text",
    )
    tm = train_fusion_model(
        "cross_attn", features, y, np.arange(40), np.arange(40, 60), cfg, 0, torch.device("cpu")
    )
    assert tm.model.fusion.query_source == "text"
