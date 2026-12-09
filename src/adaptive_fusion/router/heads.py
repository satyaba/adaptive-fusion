"""Head router (fitur routing → logit per metode) yang dapat didaftarkan. Default: ``mlp``.

Kontrak: sebuah head menerima fitur routing ``[n, F]`` dan mengeluarkan logit ``[n, n_methods]``
(diprediksi dengan ``argmax``). Registri memungkinkan menambah jenis head tanpa mengubah
``selection.py``: cukup sediakan ``grid`` (daftar spec dari blok config), ``train`` (latih → model),
``build`` (bangun model dari spec untuk memuat checkpoint), dan ``spec_from_dict``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from torch import nn

from adaptive_fusion.router.featurizers import spec_dict

TrainFn = Callable[..., nn.Module]
BuildFn = Callable[..., nn.Module]


@dataclass(frozen=True)
class HeadCandidate:
    """Satu konfigurasi head: ``kind`` + ``spec`` (hashable)."""

    kind: str
    spec: Any

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "spec": spec_dict(self.spec)}


@dataclass(frozen=True)
class HeadType:
    grid: Callable[[Mapping[str, Any]], list[Any]]
    train: TrainFn
    build: BuildFn
    spec_from_dict: Callable[[Mapping[str, Any]], Any]


HEAD_REGISTRY: dict[str, HeadType] = {}


def register_head(
    name: str,
    *,
    grid: Callable[[Mapping[str, Any]], list[Any]],
    train: TrainFn,
    build: BuildFn,
    spec_from_dict: Callable[[Mapping[str, Any]], Any],
) -> None:
    if name in HEAD_REGISTRY:
        raise ValueError(f"head '{name}' sudah terdaftar")
    HEAD_REGISTRY[name] = HeadType(grid, train, build, spec_from_dict)


def build_head(candidate: HeadCandidate, n_features: int, n_methods: int) -> nn.Module:
    if candidate.kind not in HEAD_REGISTRY:
        raise KeyError(f"head '{candidate.kind}' tidak dikenal; ada: {sorted(HEAD_REGISTRY)}")
    return HEAD_REGISTRY[candidate.kind].build(candidate.spec, n_features, n_methods)


__all__ = [
    "HEAD_REGISTRY",
    "HeadCandidate",
    "HeadType",
    "build_head",
    "register_head",
]
