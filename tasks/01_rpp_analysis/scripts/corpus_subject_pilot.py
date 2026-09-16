"""Corpus pilot: topic-calendar T_x (chosen), then person-linked mention T_x(i).

Phase A — topic calendar (locked decision): all passport-resolution days.
Phase B — person-linked: for each overlapping person id, only their mention days.

No full production write yet; Intermediate Result is inspectable tables + open consequences.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import load, resolve


def _load_rpp_bayes():
    script = Path(__file__).resolve().parent / "rpp_bayes.py"
    spec = importlib.util.spec_from_file_location("rpp_bayes", script)
    if spec is None or spec.loader is None:
        raise ImportError(script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _presence_period_frame(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    out.index = pd.PeriodIndex(out.index.astype(str), freq="D")
    out = out.sort_index()
    out.columns = out.columns.astype(str)
    return out.astype(float)


def _mention_periods(mentions: pd.DataFrame) -> pd.PeriodIndex:
    if "period" in mentions.columns:
        return pd.PeriodIndex(mentions["period"].astype(str), freq="D")
    return pd.PeriodIndex(mentions["date"].astype(str), freq="D")


def passport_topic_days(mentions: pd.DataFrame, index: pd.PeriodIndex) -> pd.Series:
    """Phase A: T_x = calendar days with ≥1 passport resolution (topic gate)."""
    periods = _mention_periods(mentions)
    return pd.Series(index.isin(periods.unique()), index=index, name="passport_topic_days")


def passport_person_days(
    mentions: pd.DataFrame,
    index: pd.PeriodIndex,
    person_id: str,
) -> pd.Series:
    """Phase B: T_x(i) = days where this person_id appears in passport mentions."""
    m = mentions.assign(
        person_id=mentions["person_id"].astype(str),
        _period=_mention_periods(mentions),
    )
    periods = m.loc[m["person_id"] == str(person_id), "_period"]
    return pd.Series(index.isin(pd.PeriodIndex(periods, freq="D").unique()), index=index)


def run_pilot(*, top_n: int = 8) -> dict:
    rpp = _load_rpp_bayes()
    presence = _presence_period_frame(load("gnb_deputy_presence"))
    mentions = load("gnb_passport_mentions")
    mentions = mentions.assign(person_id=mentions["person_id"].astype(str))

    topic = passport_topic_days(mentions, presence.index)
    s_global = rpp.compute_bayesian_rpp(presence)
    s_topic = rpp.compute_bayesian_rpp_subject(presence, topic)

    mean_topic = s_topic.where(topic, np.nan).mean(axis=0).sort_values(ascending=False)
    mean_glob_topic = s_global.where(topic, np.nan).mean(axis=0)
    summary_topic = pd.DataFrame(
        {
            "mean_S_topic_on_Tx": mean_topic,
            "mean_S_global_on_Tx": mean_glob_topic.reindex(mean_topic.index),
            "n_present_on_Tx": presence.loc[topic].sum(axis=0).reindex(mean_topic.index),
            "n_Tx_days": int(topic.sum()),
        }
    ).head(top_n)

    # Phase B: person-linked for ID overlap only
    overlap = sorted(set(presence.columns) & set(mentions["person_id"]))
    person_rows = []
    for pid in overlap:
        gate = passport_person_days(mentions, presence.index, pid)
        n_tx = int(gate.sum())
        if n_tx == 0:
            continue
        s_i = rpp.compute_bayesian_rpp_subject(presence[[pid]], gate)[pid]
        s_g = s_global[pid]
        person_rows.append(
            {
                "person_id": pid,
                "n_person_Tx": n_tx,
                "mean_S_person_on_Ti": float(s_i.where(gate, np.nan).mean()),
                "mean_S_topic_on_Tx": float(s_topic.loc[topic, pid].mean()) if topic.any() else np.nan,
                "mean_S_global_on_Ti": float(s_g.where(gate, np.nan).mean()),
                "n_present_on_Ti": float(presence.loc[gate, pid].sum()),
            }
        )
    summary_person = (
        pd.DataFrame(person_rows)
        .sort_values("mean_S_person_on_Ti", ascending=False)
        .head(top_n)
        .set_index("person_id")
        if person_rows
        else pd.DataFrame()
    )

    return {
        "presence_shape": presence.shape,
        "date_range": (str(presence.index.min()), str(presence.index.max())),
        "n_topic_Tx": int(topic.sum()),
        "n_id_overlap": len(overlap),
        "summary_topic": summary_topic,
        "summary_person": summary_person,
        "decision": (
            "T_x phase A = passport topic calendar (locked). "
            "Phase B = person-linked mention days for comparison on ID overlap."
        ),
        "assumptions": [
            "Phase A topic gate: union of passport-resolution calendar days.",
            "Phase B person gate: days where person_id appears in gnb_passport_mentions.",
            f"ID overlap presence∩mentions = {len(overlap)} of {presence.shape[1]} presence columns.",
            "President masking not applied.",
            "No full parquet write yet.",
        ],
        "open_questions": [
            "Sparse person-T_x (often <20 days): is decay gamma still meaningful?",
            "Many mention persons lack presence columns (and vice versa) — linkage/coverage work.",
            "Chair-days on topic vs person gates still open.",
            "When scaling: store both layers or only the chosen production gate?",
        ],
        "paths": {
            "presence": str(resolve("gnb_deputy_presence")),
            "mentions": str(resolve("gnb_passport_mentions")),
        },
    }


def main() -> None:
    result = run_pilot()
    print("=== Corpus pilot Intermediate Result ===")
    print(result["decision"])
    print(f"presence {result['presence_shape']}  range {result['date_range']}")
    print(f"topic T_x days: {result['n_topic_Tx']}  |  id overlap: {result['n_id_overlap']}")
    print()
    print("--- Phase A: topic calendar (chosen baseline) ---")
    print(result["summary_topic"].to_string(float_format=lambda x: f"{x:0.4f}"))
    print()
    print("--- Phase B: person-linked mentions (next compare, overlap only) ---")
    if result["summary_person"].empty:
        print("(no overlap rows)")
    else:
        print(result["summary_person"].to_string(float_format=lambda x: f"{x:0.4f}"))
    print()
    print("Assumptions:")
    for a in result["assumptions"]:
        print(f"  - {a}")
    print()
    print("Still open:")
    for q in result["open_questions"]:
        print(f"  ? {q}")


if __name__ == "__main__":
    main()
