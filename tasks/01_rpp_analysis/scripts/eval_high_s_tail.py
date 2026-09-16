"""High-S tail validation for person/topic (Step 10).

Compares subject-gated S^(x) vs global S on passport topic days T_x.
Success metric = tail (top-k / high percentiles), not overall means.

Uses GNB matrices: rpp_bayesian_global_gnb, rpp_bayesian_passport_topic_gnb.
Province cosine (Steps 8–9) is a separate track.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_io import load, save_semi_structured

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))


def _load_rpp_bayes():
    script = _SCRIPTS / "rpp_bayes.py"
    spec = importlib.util.spec_from_file_location("rpp_bayes", script)
    if spec is None or spec.loader is None:
        raise ImportError(script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _presence_date_index(presence: pd.DataFrame) -> pd.Index:
    return pd.Index(presence.index.astype(str))


def _sorted_presence_dates(presence: pd.DataFrame) -> pd.Index:
    """Chronological date labels matching build_corpus_bayesian_rpp row order."""
    return pd.Index(
        pd.PeriodIndex(_presence_date_index(presence), freq="D").sort_values().astype(str)
    )


def align_to_presence(surprise: pd.DataFrame, presence: pd.DataFrame) -> pd.DataFrame:
    """Align surprise rows/columns to presence by calendar date (not position).

    Corpus Bayesian matrices were computed on chronologically sorted presence and
    may be stored with a RangeIndex. Assigning unsorted ``presence.index`` by
    position mislabels every row — restore sorted dates, then reindex by label.
    """
    s = surprise.copy()
    s.columns = s.columns.astype(str)
    p_cols = presence.columns.astype(str)
    presence_dates = _presence_date_index(presence)
    if len(s) != len(presence):
        raise ValueError(f"row mismatch surprise={len(s)} presence={len(presence)}")

    sorted_dates = _sorted_presence_dates(presence)
    idx = pd.Index(s.index.astype(str))
    if idx.equals(presence_dates):
        s.index = presence_dates
    elif idx.equals(sorted_dates):
        s.index = sorted_dates
    else:
        # RangeIndex / non-date: assume chrono-sorted build order
        s.index = sorted_dates

    out = s.reindex(index=presence_dates, columns=p_cols)
    if bool(out.isna().to_numpy().all()):
        raise ValueError("align_to_presence produced an all-NaN frame")
    return out


def topic_gate_for_presence(
    mentions: pd.DataFrame,
    presence: pd.DataFrame,
) -> pd.Series:
    """Boolean T_x gate on presence row order (no sort — label-aligned)."""
    from corpus_subject_pilot import passport_topic_days

    presence_dates = _presence_date_index(presence)
    period_index = pd.PeriodIndex(presence_dates, freq="D")
    topic_days = passport_topic_days(mentions, period_index)
    return pd.Series(topic_days.to_numpy(), index=presence_dates, name="Tx")


def long_on_gate(
    surprise: pd.DataFrame,
    gate: pd.Series,
    *,
    value_name: str,
) -> pd.DataFrame:
    """Stack person–day values on gated days only (align gate by date label)."""
    g = gate.astype(bool)
    g.index = g.index.astype(str)
    g = g.reindex(surprise.index)
    if g.isna().any():
        raise ValueError("gate dates do not cover surprise index")
    sub = surprise.loc[g.to_numpy()]
    long = sub.stack().rename(value_name).reset_index()
    long.columns = ["date", "person_id", value_name]
    return long


def top_k_table(
    topic_long: pd.DataFrame,
    global_long: pd.DataFrame,
    naive_long: pd.DataFrame | None,
    *,
    k: int = 25,
) -> pd.DataFrame:
    """Top-k person-days by topic S, with global (+ naive) contrast columns."""
    merged = topic_long.merge(
        global_long, on=["date", "person_id"], how="left", suffixes=("", "_g")
    )
    if "S_global" not in merged.columns and "S_topic_g" in merged.columns:
        # unlikely naming; keep robust
        pass
    if naive_long is not None:
        merged = merged.merge(naive_long, on=["date", "person_id"], how="left")
    top = merged.nlargest(k, "S_topic").reset_index(drop=True)
    top["rank_topic"] = np.arange(1, len(top) + 1)
    # ranks within gate for global
    g_ranked = merged.assign(
        rank_global=merged["S_global"].rank(ascending=False, method="min")
    )
    top = top.merge(
        g_ranked[["date", "person_id", "rank_global"]],
        on=["date", "person_id"],
        how="left",
    )
    top["rank_lift"] = top["rank_global"] - top["rank_topic"]
    return top


def contrast_metrics(
    topic_long: pd.DataFrame,
    global_long: pd.DataFrame,
    *,
    k: int = 25,
    pct: float = 99.0,
) -> dict[str, Any]:
    merged = topic_long.merge(global_long, on=["date", "person_id"], how="inner")
    n = len(merged)
    if n == 0:
        raise ValueError("no gated person-days")
    thr_t = float(np.nanpercentile(merged["S_topic"], pct))
    thr_g = float(np.nanpercentile(merged["S_global"], pct))
    top_t = set(
        zip(
            merged.nlargest(k, "S_topic")["date"],
            merged.nlargest(k, "S_topic")["person_id"],
            strict=False,
        )
    )
    top_g = set(
        zip(
            merged.nlargest(k, "S_global")["date"],
            merged.nlargest(k, "S_global")["person_id"],
            strict=False,
        )
    )
    overlap = len(top_t & top_g)
    return {
        "n_gated_person_days": n,
        "top_k": k,
        "percentile": pct,
        "threshold_S_topic_pct": thr_t,
        "threshold_S_global_pct": thr_g,
        "top_k_overlap": overlap,
        "top_k_jaccard": overlap / len(top_t | top_g) if (top_t | top_g) else 0.0,
        "mean_S_topic_on_gate": float(merged["S_topic"].mean()),
        "mean_S_global_on_gate": float(merged["S_global"].mean()),
        "note": "means are regression checks only; interpret top_k / thresholds",
    }


def run_eval(*, k: int = 25, pct: float = 99.0) -> dict[str, Any]:
    rpp = _load_rpp_bayes()
    presence_raw = load("gnb_deputy_presence")
    mentions = load("gnb_passport_mentions")
    gate = topic_gate_for_presence(mentions, presence_raw)

    s_global = align_to_presence(load("rpp_bayesian_global_gnb"), presence_raw)
    s_topic = align_to_presence(load("rpp_bayesian_passport_topic_gnb"), presence_raw)

    topic_long = long_on_gate(s_topic, gate, value_name="S_topic")
    global_long = long_on_gate(s_global, gate, value_name="S_global")

    # Naive residual on presence order (PeriodIndex, unsorted — same labels as gate)
    presence_naive = presence_raw.copy()
    presence_naive.index = pd.PeriodIndex(presence_naive.index.astype(str), freq="D")
    presence_naive.columns = presence_naive.columns.astype(str)
    naive = rpp.naive_residual(presence_naive.astype(float))
    naive.index = presence_raw.index.astype(str)
    naive.columns = naive.columns.astype(str)
    naive_long = long_on_gate(naive, gate, value_name="A_minus_E")

    metrics = contrast_metrics(topic_long, global_long, k=k, pct=pct)
    top = top_k_table(topic_long, global_long, naive_long, k=k)
    metrics["n_Tx_days"] = int(gate.sum())
    return {
        "metrics": metrics,
        "top_table": top,
        "method": {
            "S_global": "rpp_bayesian_global_gnb",
            "S_topic": "rpp_bayesian_passport_topic_gnb",
            "gate": "passport topic calendar T_x (label-aligned)",
            "naive": "A-E row-mean residual on gnb_deputy_presence",
            "mask_presidents": False,
        },
    }


def main() -> None:
    result = run_eval()
    top = result["top_table"]
    records = [
        {
            "kind": "metrics",
            "method": result["method"],
            "metrics": result["metrics"],
        },
        {
            "kind": "top_person_days",
            "rows": top.to_dict(orient="records"),
        },
    ]
    path = save_semi_structured(
        records,
        logical_name="rpp_high_s_tail_eval",
        script=__file__,
        description="Step 10 high-S tail: metrics + top person-days on T_x",
        parent_sources=[
            "rpp_bayesian_global_gnb",
            "rpp_bayesian_passport_topic_gnb",
            "gnb_passport_mentions",
        ],
    )
    print("Wrote:", path)
    print("metrics:", result["metrics"])
    print("top-5:")
    print(top.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
