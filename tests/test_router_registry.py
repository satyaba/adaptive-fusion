"""Tes registry featurizer/head (P2): jenis baru didaftarkan tanpa mengubah selection/pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from adaptive_fusion.router.featurizers import (
    FEATURIZER_REGISTRY,
    FeaturizerCandidate,
    RouterFeaturizer,
    build_featurizer,
    register_featurizer,
)
from adaptive_fusion.router.heads import HEAD_REGISTRY, HeadCandidate, register_head
from adaptive_fusion.router.selection import run_selection


@dataclass(frozen=True, order=True)
class DummySpec:
    width: int


@register_featurizer("dummy_sep")
class DummyFeaturizer(RouterFeaturizer):
    """Sinyal routing mainan: x - mean(train), dipotong ``width`` kolom."""

    @classmethod
    def grid(cls, block):
        return [DummySpec(int(w)) for w in block.get("widths", [2])]

    @classmethod
    def tie_key(cls, spec):
        return (spec.width,)

    @property
    def n_features(self) -> int:
        return self.spec.width

    def fit(self, x_train: np.ndarray) -> DummyFeaturizer:
        self.mean_ = x_train.mean(0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_)[:, : self.spec.width]


@dataclass(frozen=True)
class LinearHeadSpec:
    lr: float = 0.2
    epochs: int = 200


def _train_linear(spec, p_tr, y_tr, p_va, y_va, seed, n_methods):
    torch.manual_seed(seed)
    model = nn.Linear(p_tr.shape[1], n_methods)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr)
    x, y = torch.as_tensor(p_tr), torch.as_tensor(y_tr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(spec.epochs):
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
    model.eval()
    return model


register_head(
    "linear",
    grid=lambda block: [LinearHeadSpec()],
    train=_train_linear,
    build=lambda spec, n_features, n_methods: nn.Linear(n_features, n_methods),
    spec_from_dict=lambda d: LinearHeadSpec(**d),
)


def test_registries_contain_new_kinds():
    assert FEATURIZER_REGISTRY["dummy_sep"] is DummyFeaturizer
    assert "linear" in HEAD_REGISTRY


def test_build_featurizer_fit_transform():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 5))
    fz = build_featurizer(FeaturizerCandidate("dummy_sep", DummySpec(3)), seed=0).fit(x)
    assert fz.n_features == 3
    assert fz.transform(x).shape == (20, 3)


def test_run_selection_with_custom_featurizer_and_head():
    """Featurizer mainan + head linear: menambah jenis tanpa menyentuh selection.py."""
    rng = np.random.default_rng(1)
    g_tr, g_va = rng.integers(0, 2, 60), rng.integers(0, 2, 40)
    p_tr, p_va = np.eye(2)[g_tr].astype(np.float32), np.eye(2)[g_va].astype(np.float32)
    y_router_train, y_router_val = g_tr, g_va
    y_val = rng.integers(0, 2, 40)
    pred_val = np.stack(
        [
            np.where(g_va == 0, y_val, 1 - y_val),
            np.where(g_va == 1, y_val, 1 - y_val),
            1 - y_val,
        ]
    )
    fc = FeaturizerCandidate("dummy_sep", DummySpec(2))
    hc = HeadCandidate("linear", LinearHeadSpec())
    res = run_selection(
        {fc: (p_tr, p_va)},
        [fc],
        [hc],
        y_router_train,
        y_router_val,
        pred_val,
        y_val,
        seed=0,
    )
    assert res.featurizer.kind == "dummy_sep"
    assert res.head.kind == "linear"
    assert res.val_dynamic_acc == 1.0
    assert res.table[0]["featurizer"]["kind"] == "dummy_sep"
    assert res.table[0]["head"]["kind"] == "linear"
