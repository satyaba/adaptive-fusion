"""Seleksi featurizer/head di val (Q4) dan kontrol permutasi dengan seleksi berulang (GMM-006).

Mesin seleksi netral terhadap jenis featurizer (sinyal routing) dan head (pemetaan → logit). Jenis
diplih lewat registri ``featurizers.py`` / ``heads.py``. Untuk kompatibilitas, ``run_selection``
masih menerima ``GMMConfig``/``RouterConfig`` mentah (dianggap kind ``gmm``/``mlp``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from adaptive_fusion.router.featurizers import (
    FeaturizerCandidate,
    featurizer_tie_key,
)
from adaptive_fusion.router.gmm import GMMConfig, gmm_grid  # noqa: F401  (gmm_grid re-export)
from adaptive_fusion.router.heads import HEAD_REGISTRY, HeadCandidate
from adaptive_fusion.router.metrics import select_per_sample
from adaptive_fusion.router.mlp import (
    RouterConfig,
    predict_routes,
    router_grid,  # noqa: F401  (router_grid re-export)
    train_router,
)

# posterior (train, val) per kandidat featurizer; tidak bergantung label → di-cache antar permutasi.
PosteriorCache = Mapping[FeaturizerCandidate, tuple[np.ndarray, np.ndarray]]


def _as_featurizer_candidate(value: Any) -> FeaturizerCandidate:
    if isinstance(value, FeaturizerCandidate):
        return value
    if isinstance(value, GMMConfig):
        return FeaturizerCandidate("gmm", value)
    raise TypeError(f"kandidat featurizer tidak dikenal: {type(value).__name__}")


def _as_head_candidate(value: Any) -> HeadCandidate:
    if isinstance(value, HeadCandidate):
        return value
    if isinstance(value, RouterConfig):
        return HeadCandidate("mlp", value)
    raise TypeError(f"kandidat head tidak dikenal: {type(value).__name__}")


def _train_head(
    candidate: HeadCandidate,
    p_train: np.ndarray,
    y_train: np.ndarray,
    p_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    n_methods: int,
):
    # mlp memanggil ``train_router`` lewat nama modul (agen uji bisa mem-patch untuk menghitung).
    if candidate.kind == "mlp":
        return train_router(p_train, y_train, p_val, y_val, candidate.spec, seed, n_methods)
    return HEAD_REGISTRY[candidate.kind].train(
        candidate.spec, p_train, y_train, p_val, y_val, seed, n_methods
    )


def _table_row(
    featurizer: FeaturizerCandidate,
    head: HeadCandidate,
    dyn_correct: int,
    router_correct: int,
    n_val: int,
    routes: np.ndarray,
    n_methods: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "featurizer": featurizer.to_dict(),
        "head": head.to_dict(),
        "val_dynamic_acc": dyn_correct / n_val,
        "val_router_acc": router_correct / n_val,
        "val_routing_counts": np.bincount(routes, minlength=n_methods).tolist(),
    }
    # Kunci gaya lama untuk skrip laporan/diagnosis Amazon (kind default gmm/mlp).
    if featurizer.kind == "gmm":
        row["gmm"] = featurizer.to_dict()["spec"]
    if head.kind == "mlp":
        row["router"] = head.to_dict()["spec"]
    return row


@dataclass
class SelectionResult:
    featurizer: FeaturizerCandidate
    head: HeadCandidate
    model: Any
    val_dynamic_correct: int
    val_router_correct: int
    n_val: int
    table: list[dict[str, Any]]

    @property
    def val_dynamic_acc(self) -> float:
        return self.val_dynamic_correct / self.n_val

    @property
    def val_router_acc(self) -> float:
        return self.val_router_correct / self.n_val

    # Kompatibilitas akses lama (res.gmm / res.router).
    @property
    def gmm(self) -> Any:
        return self.featurizer.spec

    @property
    def router(self) -> Any:
        return self.head.spec


def run_selection(
    posteriors: PosteriorCache,
    featurizer_candidates: Sequence[FeaturizerCandidate | GMMConfig],
    head_candidates: Sequence[HeadCandidate | RouterConfig],
    y_router_train: np.ndarray,
    y_router_val: np.ndarray,
    pred_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    keep_table: bool = True,
) -> SelectionResult:
    """Pilih kandidat dengan akurasi Dynamic val tertinggi; seri → key featurizer terkecil.

    ``pred_val`` = prediksi kelas model Full ``[n_methods, n_val]``.
    """
    cache = {_as_featurizer_candidate(k): v for k, v in posteriors.items()}
    featurizers = [_as_featurizer_candidate(f) for f in featurizer_candidates]
    heads = [_as_head_candidate(h) for h in head_candidates]
    n_methods = pred_val.shape[0]
    best: SelectionResult | None = None
    table: list[dict[str, Any]] = []
    for fc in featurizers:
        p_train, p_val = cache[fc]
        for hc in heads:
            model = _train_head(hc, p_train, y_router_train, p_val, y_router_val, seed, n_methods)
            routes = predict_routes(model, p_val)
            dyn_correct = int((select_per_sample(pred_val, routes) == y_val).sum())
            router_correct = int((routes == y_router_val).sum())
            if keep_table:
                table.append(
                    _table_row(fc, hc, dyn_correct, router_correct, len(y_val), routes, n_methods)
                )
            better = best is None or (
                dyn_correct > best.val_dynamic_correct
                or (
                    dyn_correct == best.val_dynamic_correct
                    and featurizer_tie_key(fc) < featurizer_tie_key(best.featurizer)
                )
            )
            if better:
                best = SelectionResult(fc, hc, model, dyn_correct, router_correct, len(y_val), [])
    assert best is not None
    best.table = table
    return best


def permutation_null(
    posteriors: PosteriorCache,
    featurizer_candidates: Sequence[FeaturizerCandidate | GMMConfig],
    head_candidates: Sequence[HeadCandidate | RouterConfig],
    y_router_train: np.ndarray,
    y_router_val: np.ndarray,
    pred_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    n_permutations: int,
) -> list[dict[str, float]]:
    """Ulangi seluruh prosedur seleksi dengan label router train diacak (spec §8, GMM-006)."""
    null = []
    for r in range(n_permutations):
        rng = np.random.default_rng([seed, r])
        shuffled = rng.permutation(y_router_train)
        res = run_selection(
            posteriors,
            featurizer_candidates,
            head_candidates,
            shuffled,
            y_router_val,
            pred_val,
            y_val,
            seed,
            keep_table=False,
        )
        null.append({"val_dynamic_acc": res.val_dynamic_acc, "val_router_acc": res.val_router_acc})
    return null


def permutation_summary(observed: float, null_scores: Sequence[float]) -> dict[str, Any]:
    scores = np.asarray(null_scores, dtype=np.float64)
    if scores.size == 0:
        return {"n_permutations": 0, "p_value": None, "null_p95": None, "exceeds_p95": None}
    p95 = float(np.percentile(scores, 95))
    return {
        "n_permutations": int(scores.size),
        "null_scores": scores.tolist(),
        "null_mean": float(scores.mean()),
        "null_p95": p95,
        "observed": float(observed),
        "exceeds_p95": bool(observed > p95),
        "p_value": float((1 + (scores >= observed).sum()) / (scores.size + 1)),
    }


def independent_expectation(y_true: np.ndarray, routes: np.ndarray, n_methods: int) -> float:
    """Akurasi router acak-independen: Σ_j p_j · q_j (bukan akurasi mayoritas)."""
    p = np.bincount(y_true, minlength=n_methods) / len(y_true)
    q = np.bincount(routes, minlength=n_methods) / len(routes)
    return float((p * q).sum())


__all__ = [
    "SelectionResult",
    "gmm_grid",
    "independent_expectation",
    "permutation_null",
    "permutation_summary",
    "router_grid",
    "run_selection",
]
