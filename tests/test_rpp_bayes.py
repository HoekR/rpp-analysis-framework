"""Tests for Bayesian RPP reference module."""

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
    / "rpp_bayes.py"
)


def _load_rpp_bayes():
    spec = importlib.util.spec_from_file_location("rpp_bayes", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rpp_bayes = _load_rpp_bayes()
beta_kl = rpp_bayes.beta_kl
compute_bayesian_rpp = rpp_bayes.compute_bayesian_rpp
naive_residual = rpp_bayes.naive_residual
run_spike_demo = rpp_bayes.run_spike_demo


def test_beta_kl_nonnegative_and_zero_when_equal():
    assert float(beta_kl(2.0, 3.0, 2.0, 3.0)) == pytest.approx(0.0, abs=1e-12)
    assert float(beta_kl(5.0, 1.0, 1.0, 1.0)) > 0.0


def test_surprise_nonnegative_window_and_decay():
    idx = pd.period_range("1626-01-01", periods=20, freq="D")
    presence = pd.DataFrame(
        {
            "a": [1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1],
            "b": [0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
        },
        index=idx,
    )
    s_w = compute_bayesian_rpp(presence, memory="window", window=7)
    s_d = compute_bayesian_rpp(presence, memory="decay", gamma=0.95)
    assert (s_w.to_numpy() >= -1e-12).all()
    assert (s_d.to_numpy() >= -1e-12).all()
    assert s_w.shape == presence.shape


def test_late_entrant_global_assembly_baseline():
    idx = pd.period_range("1626-01-01", periods=10, freq="D")
    # Assembly mostly present; late entrant starts at day 5.
    presence = pd.DataFrame(
        {
            "old": np.ones(10),
            "late": [np.nan] * 5 + [0, 0, 1, 0, 0],
        },
        index=idx,
    )
    s = compute_bayesian_rpp(
        presence,
        memory="window",
        window=5,
        baseline="global_assembly",
        baseline_strength=2.0,
    )
    assert s["late"].iloc[:5].eq(0.0).all()
    # First observation day for late: prior ≈ high assembly rate → absence is surprising
    assert s.loc[idx[5], "late"] > 0.0


def test_province_baseline_differs_from_global_when_mates_sparse():
    """Province prior uses mate rate; differs from assembly when provinces diverge."""
    idx = pd.period_range("1626-01-01", periods=12, freq="D")
    # Holland mates almost always present; Zeeland mate almost never.
    # Late Zeelander enters at t=6 with absence → province prior ≈ 0 → less surprise
    # than global prior (pulled up by Holland).
    presence = pd.DataFrame(
        {
            "h1": np.ones(12),
            "h2": np.ones(12),
            "z1": np.zeros(12),
            "late_z": [np.nan] * 6 + [0, 0, 0, 1, 0, 0],
        },
        index=idx,
    )
    province_of = {
        "h1": "Holland",
        "h2": "Holland",
        "z1": "Zeeland",
        "late_z": "Zeeland",
    }
    s_gab = compute_bayesian_rpp(
        presence,
        memory="window",
        window=6,
        baseline="global_assembly",
        baseline_strength=4.0,
    )
    s_prov = compute_bayesian_rpp(
        presence,
        memory="window",
        window=6,
        baseline="province",
        province_of=province_of,
        baseline_strength=4.0,
    )
    # First day late_z is absent: global expects high attendance → larger KL
    assert s_gab.loc[idx[6], "late_z"] > s_prov.loc[idx[6], "late_z"]


def test_province_baseline_requires_map():
    idx = pd.period_range("1626-01-01", periods=5, freq="D")
    presence = pd.DataFrame({"a": [1, 0, 1, 0, 1]}, index=idx)
    with pytest.raises(ValueError, match="province_of"):
        compute_bayesian_rpp(presence, baseline="province")


def test_president_masking_skips_update():
    idx = pd.period_range("1626-01-01", periods=8, freq="D")
    presence = pd.DataFrame({"p": [0, 0, 0, 1, 0, 0, 0, 0]}, index=idx)
    is_pres = pd.DataFrame({"p": [False] * 8}, index=idx)
    is_pres.iloc[3, 0] = True  # only presence day is chair day

    s_mask = compute_bayesian_rpp(
        presence,
        memory="window",
        window=8,
        is_president=is_pres,
        mask_presidents=True,
    )
    s_raw = compute_bayesian_rpp(
        presence,
        memory="window",
        window=8,
        is_president=is_pres,
        mask_presidents=False,
    )
    assert s_mask.loc[idx[3], "p"] == pytest.approx(0.0)
    assert s_raw.loc[idx[3], "p"] > s_mask.loc[idx[3], "p"]


def test_spike_rarer_than_routine():
    presence = rpp_bayes._synthetic_presence(60)
    s = compute_bayesian_rpp(presence)  # default decay
    spike = presence.index[40]
    assert s.loc[spike, "rare_vloot"] > s.loc[spike, "routine"]


def test_naive_residual_shape():
    presence = rpp_bayes._synthetic_presence(10)
    r = naive_residual(presence)
    assert r.shape == presence.shape


def test_default_memory_is_decay():
    presence = rpp_bayes._synthetic_presence(20)
    s_default = compute_bayesian_rpp(presence)
    s_decay = compute_bayesian_rpp(presence, memory="decay", gamma=0.99)
    pd.testing.assert_frame_equal(s_default, s_decay)


def test_compare_naive_window_decay_keys():
    presence = rpp_bayes._synthetic_presence(20)
    comps = rpp_bayes.compare_naive_window_decay(presence, window=10, gamma=0.99)
    assert set(comps) == {"naive", "bayes_window", "bayes_decay"}
    assert comps["naive"].shape == presence.shape


def test_run_spike_demo_returns_summary(capsys):
    summary = run_spike_demo()
    captured = capsys.readouterr()
    assert "rare_vloot" in captured.out
    assert "S_window" in captured.out or "window" in captured.out.lower()
    assert set(summary.index) == {"routine", "rare_vloot"}
    assert {"naive_A_minus_E", "S_window", "S_decay_default"} <= set(summary.columns)


def test_subject_layer_ignores_non_subject_habituation():
    presence, subject = rpp_bayes._synthetic_subject_contrast()
    s_global = compute_bayesian_rpp(presence)
    s_subj = rpp_bayes.compute_bayesian_rpp_subject(presence, subject)

    # Off-subject days: subject surprise is zero
    assert s_subj.loc[~subject.to_numpy(), "focus"].eq(0.0).all()

    habit_first = presence.index[20]
    vloot_first = presence.index[50]
    # Global has adapted after habit week → first Vloot day is less surprising globally
    assert s_global.loc[vloot_first, "focus"] < s_global.loc[habit_first, "focus"]
    # Subject layer never saw the habit week → first Vloot day stays sharply surprising
    assert s_subj.loc[vloot_first, "focus"] > s_global.loc[vloot_first, "focus"]
    assert s_subj.loc[vloot_first, "focus"] > 0.15


def test_subject_demo_runs(capsys):
    summary = rpp_bayes.run_subject_demo()
    assert "habit_week_first" in summary.index
    assert "vloot_week_first" in summary.index
    assert "S_vloot" in summary.columns
    out = capsys.readouterr().out
    assert "Vloot" in out or "vloot" in out.lower()
