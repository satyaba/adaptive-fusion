"""Tes rekap hasil paper (agregasi ringkasan lintas dataset)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _datasets(mod):
    datasets = [(label, REPO / path) for label, path in mod.DEFAULT_DATASETS]
    assert all(path.exists() for _, path in datasets), "ringkasan dataset hasil T7 harus ada"
    return datasets


def test_paper_results_reads_all_available_datasets():
    mod = load_script("paper_results")
    rows = mod.build_rows(_datasets(mod))
    seen = {r["dataset"] for r in rows}
    assert {"Clothing 85k", "Electronics 85k", "MOSEI"} <= seen
    assert any(r["row"] == "dynamic" and r["metric"] == "accuracy" for r in rows)
    assert any(r["row"] == "oracle" for r in rows)


def test_paper_results_markdown_has_tables():
    mod = load_script("paper_results")
    md = mod.markdown(_datasets(mod))
    assert "Accuracy" in md
    assert "Dynamic" in md
    assert "McNemar" in md
    assert "Oracle gap" in md
