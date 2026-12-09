"""Loader generik (bring-your-own-embeddings): .npy/.npz per modalitas + file label.

Dipakai alur dataset-agnostik (``docs/notebook-dataset-agnostic.md``). Tidak tahu apa pun tentang
Amazon: hanya membaca file, memfilter baris yang tidak finite, dan membangun ``MultimodalData``
beserta fingerprint sumber. Jumlah dan nama modalitas bebas.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_fusion.data.base import MultimodalData, Split, check_split, dataset_from_arrays
from adaptive_fusion.utils.artifacts import sha256_file, sha256_json


@dataclass(frozen=True)
class FeatureSpec:
    """Satu modalitas: ``.npy`` (``key is None``) atau key tertentu dari ``.npz``."""

    path: Path
    key: str | None = None


@dataclass(frozen=True)
class LabelSpec:
    """Label: ``.npy`` (``column is None``) atau kolom CSV.

    - ``column`` diisi, ``min_rating`` isi → ``(nilai >= min_rating)`` (biner);
    - ``column`` diisi, tanpa ``min_rating`` → nilai kolom langsung (integer 0..C-1).
    """

    path: Path
    column: str | None = None
    min_rating: float | None = None


def _as_feature_spec(value: FeatureSpec | str | Path) -> FeatureSpec:
    if isinstance(value, FeatureSpec):
        return value
    return FeatureSpec(Path(value))


def _as_label_spec(value: LabelSpec | str | Path) -> LabelSpec:
    if isinstance(value, LabelSpec):
        return value
    return LabelSpec(Path(value))


def _read_feature(spec: FeatureSpec) -> np.ndarray:
    if spec.key is None:
        if spec.path.suffix == ".npz":
            raise ValueError(f"'{spec.path}' adalah .npz; beri 'key' lewat FeatureSpec")
        arr = np.load(spec.path)
    else:
        with np.load(spec.path) as npz:
            if spec.key not in npz.files:
                raise KeyError(
                    f"key '{spec.key}' tidak ada di {spec.path}; ada: {sorted(npz.files)}"
                )
            arr = npz[spec.key]
    if arr.ndim != 2:
        raise ValueError(f"modalitas '{spec.path}' harus [n, d], dapat {arr.shape}")
    return arr


def _integral(y: np.ndarray, path: Path) -> np.ndarray:
    if np.issubdtype(y.dtype, np.integer):
        return y.astype(np.int64)
    if not np.allclose(y, np.round(y)):
        raise ValueError(f"label di {path} bukan bilangan bulat")
    return np.round(y).astype(np.int64)


def _read_labels(spec: LabelSpec, n: int) -> tuple[np.ndarray, dict[str, object]]:
    if spec.column is None:
        y = _integral(np.asarray(np.load(spec.path)), spec.path)
        if y.ndim != 1:
            raise ValueError(f"label di {spec.path} harus 1-D, dapat {y.shape}")
        rule: dict[str, object] = {"labels": sha256_file(spec.path)}
    else:
        df = pd.read_csv(spec.path)
        if spec.column not in df.columns:
            raise KeyError(
                f"kolom '{spec.column}' tidak ada di {spec.path}; ada: {list(df.columns)}"
            )
        col = df[spec.column]
        if spec.min_rating is not None:
            y = (col.to_numpy(dtype=float) >= spec.min_rating).astype(np.int64)
            rule = {
                "labels": sha256_file(spec.path),
                "column": spec.column,
                "min_rating": spec.min_rating,
            }
        else:
            y = _integral(col.to_numpy(), spec.path)
            rule = {"labels": sha256_file(spec.path), "column": spec.column}
    if len(y) != n:
        raise ValueError(f"label punya {len(y)} baris, fitur punya {n}")
    return y, rule


def load_embeddings_dataset(
    dataset_id: str,
    features: Mapping[str, FeatureSpec | str | Path],
    labels: LabelSpec | str | Path,
) -> MultimodalData:
    """Baca embedding + label dari file, buang baris non-finite, kembalikan ``MultimodalData``.

    Fingerprint sumber = SHA256 file tiap modalitas + aturan label, sehingga mengganti file atau
    aturan label menghasilkan fingerprint (dan ``run_id``) baru.
    """
    if not features:
        raise ValueError("features tidak boleh kosong")
    feat_specs = {name: _as_feature_spec(v) for name, v in features.items()}
    label_spec = _as_label_spec(labels)

    arrays = {name: _read_feature(spec) for name, spec in feat_specs.items()}
    n = len(next(iter(arrays.values())))
    for name, arr in arrays.items():
        if arr.shape[0] != n:
            raise ValueError(f"modalitas '{name}' punya {arr.shape[0]} baris, acuan {n}")
    y_full, label_rule = _read_labels(label_spec, n)

    valid = np.all([np.isfinite(arr).all(axis=1) for arr in arrays.values()], axis=0)
    kept = np.unique(y_full[valid])
    if kept.size and kept.tolist() != list(range(int(y_full[valid].max()) + 1)):
        raise ValueError("ada kelas kosong setelah membuang sampel tanpa embedding valid")

    hashes = {f"embedding:{name}": sha256_file(spec.path) for name, spec in feat_specs.items()}
    fingerprint = sha256_json({**hashes, **label_rule})
    source_row = np.flatnonzero(valid).astype(np.int64)
    return dataset_from_arrays(
        dataset_id,
        {name: arr[valid] for name, arr in arrays.items()},
        y_full[valid],
        source_row=source_row,
        source_fingerprint=fingerprint,
    )


# Alias split MOSEI/umum -> kanonik.
_SPLIT_ALIASES = {
    "train": "train",
    "test": "test",
    "val": "val",
    "valid": "val",
    "validation": "val",
}


def split_from_column(path: str | Path, column: str, data: MultimodalData) -> Split:
    """Bangun ``Split`` dari kolom split di CSV (mis. split resmi MOSEI), urut indeks terfilter.

    Pemetaan lewat ``data.source_row`` sehingga tahan terhadap baris yang dibuang mask valid.
    Nilai yang dikenal: ``train``/``val``/``valid``/``validation``/``test``.
    """
    df = pd.read_csv(path)
    if column not in df.columns:
        raise KeyError(f"kolom '{column}' tidak ada di {path}; ada: {list(df.columns)}")
    raw = df[column].to_numpy()
    max_src = int(data.source_row.max()) if data.source_row.size else -1
    if len(raw) <= max_src:
        raise ValueError(f"{path} punya {len(raw)} baris, source_row maks {max_src}")
    names = np.array(
        [_SPLIT_ALIASES.get(str(raw[i]).strip().lower(), str(raw[i]).strip().lower())
         for i in data.source_row],
        dtype=object,
    )
    split = Split(
        train=np.flatnonzero(names == "train").astype(np.int64),
        val=np.flatnonzero(names == "val").astype(np.int64),
        test=np.flatnonzero(names == "test").astype(np.int64),
    )
    check_split(split, data.n)
    return split


__all__ = ["FeatureSpec", "LabelSpec", "load_embeddings_dataset", "split_from_column"]
