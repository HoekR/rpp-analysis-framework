"""Tests for intergewestelijke cosine (Step 8 helpers)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "tasks"
    / "01_rpp_analysis"
    / "scripts"
    / "eval_province_cosine.py"
)


def _load_mod():
    spec = importlib.util.spec_from_file_location("eval_province_cosine", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load_mod()


def test_clean_attendance_dates_strips_fraction():
    att = pd.DataFrame(
        {
            "id": ["A", "B"],
            "date": ["1616-06-07.1", "1616-06-08"],
            "delegate": [1, 1],
            "president": [0, 0],
            "provincie": ["Holland", "Holland"],
        }
    )
    cleaned, n = mod.clean_attendance_dates(att)
    assert n == 1
    assert list(cleaned["date"]) == ["1616-06-07", "1616-06-08"]


def test_normalize_overijsel_typo():
    s, n = mod.normalize_provincie(pd.Series(["Holland", "Overijsel", "Overijssel"]))
    assert n == 1
    assert list(s) == ["Holland", "Overijssel", "Overijssel"]


def test_person_province_map_typo_and_fill():
    delegates = [{"id": "G1", "provincie": "Overijsel"}]
    attendance = pd.DataFrame(
        {
            "id": ["G1", "G2"],
            "provincie": ["Overijsel", "Zeeland"],
            "date": ["1620-01-01", "1620-01-01"],
            "delegate": [1, 1],
            "president": [0, 0],
        }
    )
    mapped, meta = mod.person_province_map(delegates, attendance)
    assert mapped["G1"] == "Overijssel"
    assert mapped["G2"] == "Zeeland"
    assert meta["n_typo_overijsel_delegates"] == 1


def test_attendance_to_presence_nan_before_start():
    att = pd.DataFrame(
        {
            "id": ["A", "A", "B"],
            "date": ["1620-01-02", "1620-01-03", "1620-01-03"],
            "delegate": [1, 1, 1],
            "president": [0, 0, 0],
            "provincie": ["Holland", "Holland", "Zeeland"],
        }
    )
    p = mod.attendance_to_presence(att)
    assert pd.isna(p.loc["1620-01-02", "B"])
    assert p.loc["1620-01-02", "A"] == 1.0
    assert p.loc["1620-01-03", "B"] == 1.0


def test_identical_gewest_profiles_cosine_one():
    idx = pd.RangeIndex(10)
    S = pd.DataFrame(
        {
            "1": np.linspace(0.1, 1.0, 10),
            "2": np.linspace(0.1, 1.0, 10),
            "3": np.linspace(0.1, 1.0, 10),
        },
        index=idx,
    )
    province_of = pd.Series({"1": "Holland", "2": "Holland", "3": "Zeeland"})
    profiles, cov = mod.gewest_time_profile(S, province_of)
    assert cov["n_mapped_persons"] == 3
    cos = mod.pairwise_cosine(profiles)
    assert cos.loc["Holland", "Zeeland"] == pytest.approx(1.0, abs=1e-9)


def test_attendance_to_president_mask():
    att = pd.DataFrame(
        {
            "id": ["A", "A", "B"],
            "date": ["1620-01-01", "1620-01-02", "1620-01-02"],
            "delegate": [1, 2, 1],
            "president": [0, 1, 0],
            "provincie": ["Holland", "Holland", "Zeeland"],
        }
    )
    presence = mod.attendance_to_presence(att)
    mask = mod.attendance_to_president_mask(att, presence)
    assert bool(mask.loc["1620-01-02", "A"]) is True
    assert bool(mask.loc["1620-01-01", "A"]) is False
    assert bool(mask.loc["1620-01-02", "B"]) is False


def test_cosine_delta():
    a = pd.DataFrame(
        {"Holland": [1.0, 0.5], "Zeeland": [0.5, 1.0]},
        index=["Holland", "Zeeland"],
    )
    b = pd.DataFrame(
        {"Holland": [1.0, 0.2], "Zeeland": [0.2, 1.0]},
        index=["Holland", "Zeeland"],
    )
    d = mod.cosine_delta(a, b)
    assert d.loc["Holland", "Zeeland"] == pytest.approx(0.3)


def test_orthogonal_profiles_cosine_near_zero():
    idx = pd.RangeIndex(4)
    S = pd.DataFrame(
        {"1": [1.0, 0.0, 1.0, 0.0], "2": [0.0, 1.0, 0.0, 1.0]},
        index=idx,
    )
    province_of = pd.Series({"1": "A", "2": "B"})
    profiles, _ = mod.gewest_time_profile(S, province_of)
    cos = mod.pairwise_cosine(profiles)
    assert cos.loc["A", "B"] == pytest.approx(0.0, abs=1e-9)
