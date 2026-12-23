"""Slow reproduction check: re-run the whole pipeline from data/derived and compare with results/.

Not part of the default run (see ``addopts`` in pyproject.toml). Run with:
    python -m pytest -m slow tests/test_reproduce.py
"""
from __future__ import annotations

import json
import math

import pytest

from npalloc import backtest, pipeline


def mismatches(a, b, path="") -> list[tuple[str, object, object]]:
    """Every leaf of ``a`` (recomputed) that differs from ``b`` (committed)."""
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        return [m for k in a if k != "seconds" for m in mismatches(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in mismatches(x, y, f"{path}[{i}]")]
    if isinstance(a, float) and isinstance(b, float):
        return [] if math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) else [(path, a, b)]
    return [] if a == b else [(path, a, b)]


@pytest.mark.slow
def test_pipeline_reproduces_committed_results(root, params):
    data = pipeline.load_launch_data(root, params)
    fc, table, models = pipeline.evaluate_forecasts(data, params)
    alloc, _ = backtest.run(data, models, table, params, root)
    want_fc = json.loads((root / "results" / "forecast.json").read_text(encoding="utf-8"))
    want_al = json.loads((root / "results" / "allocation.json").read_text(encoding="utf-8"))
    bad = mismatches(json.loads(json.dumps(fc, default=float)), want_fc, "forecast")
    bad += mismatches(json.loads(json.dumps(alloc, default=float)), want_al, "allocation")
    assert not bad, "\n".join(f"{p}: {x} != {y}" for p, x, y in bad)
