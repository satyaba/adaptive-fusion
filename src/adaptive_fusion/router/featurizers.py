"""Featurizer routing (sinyal router) yang dapat didaftarkan. Default: ``gmm``.

Kontrak ``RouterFeaturizer``: ``fit(x_train)`` lalu ``transform(x)`` → matriks fitur routing
``[n, F]``. Tidak memakai label, jadi aman dihitung untuk split apa pun.

Registri ini memungkinkan menambah jenis sinyal routing (mis. deskriptor interaksi antar modalitas)
tanpa mengubah ``selection.py`` atau pipeline: cukup implementasi kelas, ``@register_featurizer``,
lalu pilih lewat config ``router.featurizers``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, ClassVar

import numpy as np


def spec_dict(spec: Any) -> dict[str, Any]:
    """Serialisasi spec (dataclass → dict) untuk hasil JSON."""
    if is_dataclass(spec) and not isinstance(spec, type):
        return asdict(spec)
    if isinstance(spec, Mapping):
        return dict(spec)
    return dict(vars(spec))


@dataclass(frozen=True)
class FeaturizerCandidate:
    """Satu konfigurasi featurizer: ``kind`` + ``spec`` (hashable)."""

    kind: str
    spec: Any

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "spec": spec_dict(self.spec)}


class RouterFeaturizer(ABC):
    kind: ClassVar[str] = ""

    def __init__(self, spec: Any, seed: int, opts: Mapping[str, Any] | None = None) -> None:
        self.spec = spec
        self.seed = seed
        self.opts = dict(opts or {})

    @abstractmethod
    def fit(self, x_train: np.ndarray) -> RouterFeaturizer: ...

    @abstractmethod
    def transform(self, x: np.ndarray) -> np.ndarray: ...

    @property
    @abstractmethod
    def n_features(self) -> int: ...

    @classmethod
    @abstractmethod
    def grid(cls, block: Mapping[str, Any]) -> list[Any]: ...

    @classmethod
    def tie_key(cls, spec: Any) -> tuple:
        """Kunci pemecah seri (kecil = dipilih). Default: tanpa preferensi."""
        return ()


FEATURIZER_REGISTRY: dict[str, type[RouterFeaturizer]] = {}


def register_featurizer(name: str) -> Callable[[type[RouterFeaturizer]], type[RouterFeaturizer]]:
    def decorator(cls: type[RouterFeaturizer]) -> type[RouterFeaturizer]:
        if name in FEATURIZER_REGISTRY:
            raise ValueError(f"featurizer '{name}' sudah terdaftar")
        if not issubclass(cls, RouterFeaturizer):
            raise TypeError(f"{cls.__name__} harus mewarisi RouterFeaturizer")
        cls.kind = name
        FEATURIZER_REGISTRY[name] = cls
        return cls

    return decorator


def build_featurizer(
    candidate: FeaturizerCandidate, seed: int, opts: Mapping[str, Any] | None = None
) -> RouterFeaturizer:
    if candidate.kind not in FEATURIZER_REGISTRY:
        raise KeyError(
            f"featurizer '{candidate.kind}' tidak dikenal; ada: {sorted(FEATURIZER_REGISTRY)}"
        )
    return FEATURIZER_REGISTRY[candidate.kind](candidate.spec, seed, opts)


def featurizer_tie_key(candidate: FeaturizerCandidate) -> tuple:
    return FEATURIZER_REGISTRY[candidate.kind].tie_key(candidate.spec)


__all__ = [
    "FEATURIZER_REGISTRY",
    "FeaturizerCandidate",
    "RouterFeaturizer",
    "build_featurizer",
    "featurizer_tie_key",
    "register_featurizer",
    "spec_dict",
]
