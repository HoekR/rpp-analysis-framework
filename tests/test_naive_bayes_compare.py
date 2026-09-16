"""Tests for Step 11 naive↔Bayes tail helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

_SCRIPTS = (
    Path(__file__).resolve().parents[1] / "tasks" / "01_rpp_analysis" / "scripts"
)
sys.path.insert(0, str(_SCRIPTS))
_MODULE_PATH = _SCRIPTS / "eval_naive_bayes_compare.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("eval_naive_bayes_compare", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_mod()


def test_align_naive_requires_shared_columns():
    presence = pd.DataFrame({"a": [1, 0]}, index=["d1", "d2"])
    naive = pd.DataFrame({"z": [0.1, 0.2]}, index=[0, 1])
    with pytest.raises(ValueError, match="no shared person"):
        mod.align_naive_to_presence(naive, presence)


def test_pair_topk_overlap():
    left = pd.DataFrame(
        {
            "date": ["d1", "d2", "d3"],
            "person_id": ["a", "b", "c"],
            "naive_abs": [0.9, 0.1, 0.2],
        }
    )
    right = pd.DataFrame(
        {
            "date": ["d1", "d2", "d3"],
            "person_id": ["a", "b", "c"],
            "S_global": [0.8, 0.7, 0.1],
        }
    )
    m = mod.pair_topk_metrics(
        left, right, left_col="naive_abs", right_col="S_global", k=2
    )
    assert m["top_k_overlap"] == 1  # (d1,a) only
    assert m["top_k_jaccard"] == pytest.approx(1 / 3)
