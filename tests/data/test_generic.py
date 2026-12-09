"""Tes loader generik (BYOE): .npy/.npz per modalitas + label (P0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_fusion.data.generic import (
    FeatureSpec,
    LabelSpec,
    load_embeddings_dataset,
    split_from_column,
)


def write_features(raw: Path, n: int = 40, nan_rows: tuple[int, ...] = (2, 7)) -> None:
    rng = np.random.default_rng(0)
    raw.mkdir(parents=True)
    for name, dim in {"audio": 4, "text": 3, "visual": 2}.items():
        arr = rng.normal(size=(n, dim)).astype(np.float32)
        if name == "visual":
            arr[list(nan_rows)] = np.nan
        np.save(raw / f"{name}.npy", arr)


def test_load_filters_nan_and_maps_source_rows(tmp_path):
    raw = tmp_path / "raw"
    write_features(raw)
    np.save(raw / "labels.npy", (np.arange(40) % 2).astype(np.int64))
    data = load_embeddings_dataset(
        "demo",
        {"audio": raw / "audio.npy", "text": raw / "text.npy", "visual": raw / "visual.npy"},
        raw / "labels.npy",
    )
    assert data.n == 38
    assert set(data.source_row.tolist()) == set(range(40)) - {2, 7}
    assert data.input_dims == {"audio": 4, "text": 3, "visual": 2}
    assert all(np.isfinite(v).all() for v in data.features.values())


def test_labels_from_csv_column_with_threshold(tmp_path):
    raw = tmp_path / "raw"
    write_features(raw)
    pd.DataFrame({"rating": np.arange(40) % 6}).to_csv(raw / "meta.csv", index=False)
    data = load_embeddings_dataset(
        "demo", {"audio": raw / "audio.npy"}, LabelSpec(raw / "meta.csv", column="rating")
    )
    assert data.n_classes == 6

    binary = load_embeddings_dataset(
        "demo",
        {"audio": raw / "audio.npy"},
        LabelSpec(raw / "meta.csv", column="rating", min_rating=4.0),
    )
    assert binary.n_classes == 2


def test_npz_key_feature(tmp_path):
    raw = tmp_path / "raw"
    write_features(raw)
    np.savez(raw / "stack.npz", audio=np.load(raw / "audio.npy"))
    np.save(raw / "labels.npy", np.zeros(40, dtype=np.int64))
    data = load_embeddings_dataset(
        "demo", {"audio": FeatureSpec(raw / "stack.npz", key="audio")}, raw / "labels.npy"
    )
    assert data.input_dims == {"audio": 4}
    with pytest.raises(KeyError):
        load_embeddings_dataset(
            "demo", {"audio": FeatureSpec(raw / "stack.npz", key="missing")}, raw / "labels.npy"
        )
    with pytest.raises(ValueError, match="npz"):
        load_embeddings_dataset("demo", {"audio": raw / "stack.npz"}, raw / "labels.npy")


def test_fingerprint_tracks_file_and_label_rule(tmp_path):
    raw = tmp_path / "raw"
    write_features(raw)
    labels = (np.arange(40) % 2).astype(np.int64)
    np.save(raw / "labels.npy", labels)
    base = load_embeddings_dataset("demo", {"audio": raw / "audio.npy"}, raw / "labels.npy")

    # File modalitas berubah.
    arr = np.load(raw / "audio.npy")
    arr[0, 0] += 1.0
    np.save(raw / "audio.npy", arr)
    changed = load_embeddings_dataset("demo", {"audio": raw / "audio.npy"}, raw / "labels.npy")
    assert changed.source_fingerprint != base.source_fingerprint

    # Aturan/file label berubah (file label lain dengan isi berbeda).
    np.save(raw / "labels2.npy", 1 - labels)
    relabeled = load_embeddings_dataset("demo", {"audio": raw / "audio.npy"}, raw / "labels2.npy")
    assert relabeled.source_fingerprint != changed.source_fingerprint


def test_split_from_column_uses_source_row(tmp_path):
    raw = tmp_path / "raw"
    write_features(raw, nan_rows=(2, 7))
    np.save(raw / "labels.npy", (np.arange(40) % 2).astype(np.int64))
    names = np.array(["train"] * 28 + ["valid"] * 6 + ["test"] * 6)
    pd.DataFrame({"split": names}).to_csv(raw / "meta.csv", index=False)
    data = load_embeddings_dataset(
        "demo", {"audio": raw / "audio.npy", "visual": raw / "visual.npy"}, raw / "labels.npy"
    )
    assert data.n == 38  # baris 2, 7 dibuang karena visual NaN
    split = split_from_column(raw / "meta.csv", "split", data)
    covered = np.concatenate([split.train, split.val, split.test])
    assert sorted(covered.tolist()) == sorted(range(data.n))
    with pytest.raises(KeyError):
        split_from_column(raw / "meta.csv", "tidak_ada", data)


def test_class_gap_after_mask_rejected(tmp_path):
    raw = tmp_path / "raw"
    write_features(raw)
    labels = np.zeros(40, dtype=np.int64)
    labels[2] = 1  # satu-satunya kelas 1, dan baris 2 dibuang karena visual NaN
    labels[5] = 2  # kelas 2 tetap ada setelah mask → muncul celah (1 hilang)
    np.save(raw / "labels.npy", labels)
    with pytest.raises(ValueError, match="kelas kosong"):
        load_embeddings_dataset(
            "demo", {"audio": raw / "audio.npy", "visual": raw / "visual.npy"}, raw / "labels.npy"
        )
