"""Kontrak data netral (dataset-agnostik): tipe data, split, dan fingerprint.

Modul ini tidak tahu apa pun tentang sumber data (Amazon atau lainnya). Loader spesifik
(``data/amazon.py``, ``data/generic.py``) hanya bertugas membangun ``MultimodalData`` + ``Split``.

Dua ruang indeks (spec §4): *indeks terfilter* ``0..n_valid-1`` (posisi setelah mask valid,
dipakai untuk akses fitur & split) dan *indeks sumber* ``source_row`` (nomor baris di sumber).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from adaptive_fusion.utils.artifacts import ArtifactError, sha256_file


@dataclass(frozen=True)
class MultimodalData:
    dataset_id: str
    features: dict[str, np.ndarray]  # nama modalitas -> [n_valid, dim] float32
    y: np.ndarray  # [n_valid] int64
    source_row: np.ndarray  # [n_valid] int64, indeks baris di sumber
    source_fingerprint: str

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def n_classes(self) -> int:
        return max(int(self.y.max()) + 1, 2)

    @property
    def input_dims(self) -> dict[str, int]:
        return {name: arr.shape[1] for name, arr in self.features.items()}


@dataclass(frozen=True)
class DevSplit:
    """Train + val saja. Tahap T3–T6 hanya menerima objek ini, jadi tidak bisa menyentuh test."""

    train: np.ndarray
    val: np.ndarray


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def dev(self) -> DevSplit:
        return DevSplit(train=self.train, val=self.val)


def fingerprint_arrays(features: Mapping[str, np.ndarray], y: np.ndarray) -> str:
    """Fingerprint deterministik dari isi array (nama, dtype, bentuk, byte)."""
    digest = hashlib.sha256()
    for name in sorted(features):
        arr = np.ascontiguousarray(features[name])
        digest.update(name.encode())
        digest.update(str(arr.dtype).encode())
        digest.update(str(arr.shape).encode())
        digest.update(arr.tobytes())
    digest.update(np.ascontiguousarray(y).tobytes())
    return digest.hexdigest()


def dataset_from_arrays(
    dataset_id: str,
    features: Mapping[str, np.ndarray],
    y: np.ndarray,
    *,
    source_row: np.ndarray | None = None,
    source_fingerprint: str | None = None,
) -> MultimodalData:
    """Bangun ``MultimodalData`` dari array in-memory dengan validasi bentuk/nilai.

    Tidak membuang baris: mask validitas adalah tanggung jawab pemanggil (lihat
    ``data.generic.load_embeddings_dataset``). Fingerprint default = hash isi array.
    """
    if not features:
        raise ValueError("features tidak boleh kosong")
    feats = {name: np.asarray(arr) for name, arr in features.items()}
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y harus 1-D, dapat {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"y harus integer, dapat dtype {y.dtype}")
    if y.size and y.min() < 0:
        raise ValueError("y tidak boleh negatif")
    n = len(y)
    for name, arr in feats.items():
        if arr.ndim != 2:
            raise ValueError(f"modalitas '{name}' harus [n, d], dapat {arr.shape}")
        if arr.shape[0] != n:
            raise ValueError(f"modalitas '{name}' punya {arr.shape[0]} baris, y punya {n}")
        if arr.shape[1] < 1:
            raise ValueError(f"modalitas '{name}' tidak punya fitur")
    kept = np.unique(y)
    if kept.size and kept.tolist() != list(range(int(y.max()) + 1)):
        raise ValueError("label harus 0..C-1 tanpa celah")
    if source_row is None:
        source_row = np.arange(n, dtype=np.int64)
    source_row = np.asarray(source_row, dtype=np.int64)
    if len(source_row) != n:
        raise ValueError(f"source_row punya {len(source_row)} baris, y punya {n}")
    if source_fingerprint is None:
        source_fingerprint = fingerprint_arrays(feats, y)
    return MultimodalData(
        dataset_id=dataset_id,
        features={k: v.astype(np.float32) for k, v in feats.items()},
        y=y.astype(np.int64),
        source_row=source_row,
        source_fingerprint=source_fingerprint,
    )


def make_split(y: np.ndarray, seed: int, test_size: float, val_size: float) -> Split:
    """Reproduksi persis urutan pemanggilan ``train_test_split`` di notebook (stratified)."""
    idx = np.arange(len(y))
    idx_train, idx_test, y_train, _ = train_test_split(
        idx, y, test_size=test_size, random_state=seed, stratify=y
    )
    idx_train, idx_val, _, _ = train_test_split(
        idx_train, y_train, test_size=val_size, random_state=seed, stratify=y_train
    )
    return Split(
        train=np.asarray(idx_train, dtype=np.int64),
        val=np.asarray(idx_val, dtype=np.int64),
        test=np.asarray(idx_test, dtype=np.int64),
    )


def split_payload(split: Split, data: MultimodalData, params: Mapping[str, Any]) -> dict[str, Any]:
    """Payload split.json (tanpa tulis) supaya sha256 file bisa dihitung jalur mana pun."""
    return {
        "dataset_id": data.dataset_id,
        "source_fingerprint": data.source_fingerprint,
        "params": dict(params),
        "n_valid": data.n,
        "source_row": data.source_row.tolist(),
        "train": split.train.tolist(),
        "val": split.val.tolist(),
        "test": split.test.tolist(),
    }


def save_split(split: Split, data: MultimodalData, params: Mapping[str, Any], path: Path) -> str:
    """Simpan split + pemetaan source_row + fingerprint. Mengembalikan SHA256 file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split_payload(split, data, params)))
    return sha256_file(path)


def load_split(path: Path, data: MultimodalData) -> tuple[Split, str]:
    """Baca split.json dan tolak jika dataset/fingerprint/pemetaan tidak cocok dengan data."""
    payload = json.loads(path.read_text())
    if payload["dataset_id"] != data.dataset_id:
        raise ArtifactError(
            f"split untuk dataset '{payload['dataset_id']}', bukan '{data.dataset_id}'"
        )
    if payload["source_fingerprint"] != data.source_fingerprint:
        raise ArtifactError("fingerprint sumber berubah sejak split dibuat")
    if payload["source_row"] != data.source_row.tolist():
        raise ArtifactError("pemetaan valid -> source_row tidak cocok")
    split = Split(
        train=np.asarray(payload["train"], dtype=np.int64),
        val=np.asarray(payload["val"], dtype=np.int64),
        test=np.asarray(payload["test"], dtype=np.int64),
    )
    check_split(split, data.n)
    return split, sha256_file(path)


def check_split(split: Split, n: int) -> None:
    parts = [split.train, split.val, split.test]
    joined = np.concatenate(parts)
    if len(np.unique(joined)) != len(joined):
        raise ValueError("ada indeks yang muncul di lebih dari satu split")
    if len(joined) != n or joined.min() < 0 or joined.max() >= n:
        raise ValueError("split tidak menutup tepat semua sampel valid")


__all__ = [
    "DevSplit",
    "MultimodalData",
    "Split",
    "check_split",
    "dataset_from_arrays",
    "fingerprint_arrays",
    "load_split",
    "make_split",
    "save_split",
    "split_payload",
]
