"""Reproduction check: re-run the whole pipeline from data/derived and compare with results/.

The pipeline run is marked slow and is not part of the default run (see ``addopts`` in pyproject.toml):
    python -m pytest -m slow tests/test_reproduce.py

exp/log rounding and boosting histograms differ in the last bits between CPUs. A last-bit change can move a
tree split, and rule E2 picked a boosting model at one origin, so the stock of those launches moves too.
Numbers that boosting can reach therefore get the bounds in ``tolerance``; everything else must match to
rounding. Names, flags and counts must be equal, and an interval bound must stay on the same side of zero.
NPALLOC_STRICT=1 asks for a match to rounding everywhere (passes on the machine that wrote results/).
"""
from __future__ import annotations

import json
import math
import os
import re

import pytest

from npalloc import backtest, pipeline

BOOSTED = re.compile(r"gradient_boosting|calendar|selected|random_cv|bass_bayes|prelaunch_only|weight|by_male|by_wape")
EXACT_COUNTS = {"launches", "n", "test", "train", "validated_launches", "test_launches", "objective_agree", "scenarios"}


def tolerance(path: str, strict: bool) -> tuple[float, float]:
    """(relative, absolute); a number passes when it is inside either."""
    leaf = path.rsplit(".", 1)[-1]
    if leaf in EXACT_COUNTS or ".params." in path:
        return 0.0, 0.0
    if not strict:
        if leaf == "max_relative_gap":
            return 0.0, 1e-6
        if leaf == "median_width_ratio" and BOOSTED.search(path):
            return 0.15, 0.0
        if leaf == "cost_per_launch":
            return 0.0, 0.05
        if path.startswith("allocation"):
            return 0.02, 0.002
        if BOOSTED.search(path):
            return 0.03, 0.02
    return 1e-6, 1e-7


def is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def mismatches(a, b, path: str, strict: bool = False) -> list[tuple[str, object, object]]:
    """Every leaf of ``a`` (recomputed) that does not match ``b`` (committed)."""
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        return [m for k in a if k != "seconds" for m in mismatches(a[k], b[k], f"{path}.{k}", strict)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [m for i, (x, y) in enumerate(zip(a, b)) for m in mismatches(x, y, f"{path}[{i}]", strict)]
    if is_number(a) and is_number(b):
        rel, abs_ = tolerance(path, strict)
        same_side = "_ci" not in path or (a > 0) == (b > 0)
        return [] if same_side and math.isclose(a, b, rel_tol=rel, abs_tol=abs_) else [(path, a, b)]
    return [] if type(a) is type(b) and a == b else [(path, a, b)]


def test_comparison_notices_changes_that_matter(root):
    fc = json.loads((root / "results" / "forecast.json").read_text(encoding="utf-8"))
    al = json.loads((root / "results" / "allocation.json").read_text(encoding="utf-8"))

    def changed(doc, name, keys, value):
        copy = json.loads(json.dumps(doc))
        node = copy
        for k in keys[:-1]:
            node = node[k]
        assert node[keys[-1]] != value
        node[keys[-1]] = value
        return [m[0] for m in mismatches(copy, doc, name)]

    assert mismatches(fc, fc, "forecast", strict=True) == [] and mismatches(al, al, "allocation", strict=True) == []
    median = fc["pre_launch"]["global_median"]["male"]
    assert changed(fc, "forecast", ["pre_launch", "global_median", "male"], median + 1e-4) == ["forecast.pre_launch.global_median.male"]
    assert changed(fc, "forecast", ["pre_launch", "selected", "male"], median)                   # rule E2 no better than the median
    assert not changed(fc, "forecast", ["pre_launch", "selected", "male"], fc["pre_launch"]["selected"]["male"] + 1e-3)
    assert changed(fc, "forecast", ["comparisons", "selected_vs_global_median", "male_ci", 1], -0.001)     # crosses zero
    assert changed(fc, "forecast", ["comparisons", "selected_vs_global_median", "male_significant"], True)
    assert changed(fc, "forecast", ["origins", 1, "selected"], "analogues_k10")
    gain = al["policies"]["newsvendor"]["value_gain_vs_proportional"]
    assert changed(al, "allocation", ["policies", "newsvendor", "value_gain_vs_proportional"], gain + 0.003)
    assert changed(al, "allocation", ["policies", "newsvendor", "value_gain_vs_proportional"], -gain)
    assert changed(al, "allocation", ["mip_check", "objective_agree"], al["mip_check"]["launches"] - 1)


@pytest.mark.slow
def test_pipeline_reproduces_committed_results(root, params):
    strict = os.environ.get("NPALLOC_STRICT") == "1"
    data = pipeline.load_launch_data(root, params)
    fc, table, models = pipeline.evaluate_forecasts(data, params)
    alloc, _ = backtest.run(data, models, table, params, root)
    bad = []
    for name, got in (("forecast", fc), ("allocation", alloc)):
        want = json.loads((root / "results" / f"{name}.json").read_text(encoding="utf-8"))
        bad += mismatches(json.loads(json.dumps(got, default=float)), want, name, strict)
    assert not bad, "\n".join(f"{p}: {x} != {y}" for p, x, y in bad)
