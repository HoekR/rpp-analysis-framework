"""Tests for high-S tail helpers (Step 10)."""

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
_MODULE_PATH = _SCRIPTS / "eval_high_s_tail.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("eval_high_s_tail", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_mod()


def test_top_k_prefers_topic_spikes():
    dates = ["1626-01-01", "1626-01-02", "1626-01-03"]
    topic = pd.DataFrame(
        {"a": [0.01, 0.9, 0.02], "b": [0.01, 0.05, 0.8]},
        index=dates,
    )
    glob = pd.DataFrame(
        {"a": [0.5, 0.1, 0.1], "b": [0.4, 0.1, 0.1]},
        index=dates,
    )
    gate = pd.Series([True, True, True], index=dates)
    t_long = mod.long_on_gate(topic, gate, value_name="S_topic")
    g_long = mod.long_on_gate(glob, gate, value_name="S_global")
    top = mod.top_k_table(t_long, g_long, None, k=2)
    assert list(top["person_id"]) == ["a", "b"]
    assert top.iloc[0]["S_topic"] == pytest.approx(0.9)
    metrics = mod.contrast_metrics(t_long, g_long, k=2)
    assert metrics["top_k_overlap"] < 2  # global top differs


def test_align_to_presence_restores_sorted_build_order():
    """RangeIndex surprise was built on sorted dates; presence may be unsorted."""
    unsorted = ["1630-04-03", "1626-01-02", "1626-01-01"]
    presence = pd.DataFrame(
        {"p": [1.0, 0.0, 1.0]},
        index=unsorted,
    )
    # Chrono-sorted build: row0=1626-01-01, row1=1626-01-02, row2=1630-04-03
    surprise = pd.DataFrame(
        {"p": [10.0, 20.0, 30.0]},
        index=pd.RangeIndex(3),
    )
    aligned = mod.align_to_presence(surprise, presence)
    assert list(aligned.index) == unsorted
    assert aligned.loc["1626-01-01", "p"] == pytest.approx(10.0)
    assert aligned.loc["1626-01-02", "p"] == pytest.approx(20.0)
    assert aligned.loc["1630-04-03", "p"] == pytest.approx(30.0)


def test_topic_gate_preserves_presence_order():
    """Gate flags must follow presence labels, not a sorted PeriodIndex."""
    presence = pd.DataFrame(
        {"p": [1.0, 0.0, 1.0]},
        index=["1630-04-03", "1626-01-02", "1626-01-01"],
    )
    mentions = pd.DataFrame({"date": ["1626-01-01", "1630-04-03"]})
    gate = mod.topic_gate_for_presence(mentions, presence)
    assert list(gate.index) == list(presence.index)
    assert gate.to_list() == [True, False, True]


def test_long_on_gate_aligns_by_label_not_position():
    surprise = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0]},
        index=["1626-01-03", "1626-01-01", "1626-01-02"],
    )
    # Gate in different order — must select by date label
    gate = pd.Series(
        [True, False, True],
        index=["1626-01-01", "1626-01-02", "1626-01-03"],
    )
    long = mod.long_on_gate(surprise, gate, value_name="S")
    assert set(long["date"]) == {"1626-01-01", "1626-01-03"}
    assert float(long.loc[long["date"] == "1626-01-01", "S"].iloc[0]) == pytest.approx(
        2.0
    )
