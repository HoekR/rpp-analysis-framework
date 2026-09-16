"""Step 11: side-by-side high-S tail — frozen naive vs Bayesian (GNB).

Compares frozen gnb_analysis naive L2 RPP (`rpp_deputy_norm`) to Bayesian
`S_global` / `S_topic` on passport topic days T_x.

Why not `rpp_1610` / `rpp_1610_passport`:
- `rpp_1610` uses G00… person ids (0 overlap with GNB Bayesian columns).
- `rpp_1610_passport` is person×person (38×147), not time×person.

Success metric = top-k / Jaccard on gated person-days (not overall means).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_io import load, save_semi_structured

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from eval_high_s_tail import (  # noqa: E402
    align_to_presence,
    long_on_gate,
)


def align_naive_to_presence(
    naive: pd.DataFrame,
    presence: pd.DataFrame,
) -> pd.DataFrame:
    """Map frozen naive matrix onto presence dates (row order + shared columns)."""
    n = naive.copy()
    n.columns = n.columns.astype(str)
    p_cols = presence.columns.astype(str)
    shared = [c for c in p_cols if c in set(n.columns)]
    if len(shared) == 0:
        raise ValueError("no shared person columns between naive and presence")
    if len(n) != len(presence):
        raise ValueError(
            f"row mismatch naive={len(n)} presence={len(presence)}; "
            "cannot align by position"
        )
    out = n.reindex(columns=shared)
    out.index = presence.index.astype(str)
    return out


def pair_topk_metrics(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_col: str,
    right_col: str,
    k: int = 25,
) -> dict[str, Any]:
    merged = left.merge(right, on=["date", "person_id"], how="inner")
    n = len(merged)
    if n == 0:
        raise ValueError(f"no overlap for {left_col} vs {right_col}")
    top_l = set(
        zip(
            merged.nlargest(k, left_col)["date"],
            merged.nlargest(k, left_col)["person_id"],
            strict=False,
        )
    )
    top_r = set(
        zip(
            merged.nlargest(k, right_col)["date"],
            merged.nlargest(k, right_col)["person_id"],
            strict=False,
        )
    )
    overlap = len(top_l & top_r)
    return {
        "n_person_days": n,
        "top_k": k,
        "top_k_overlap": overlap,
        "top_k_jaccard": overlap / len(top_l | top_r) if (top_l | top_r) else 0.0,
        "mean_left": float(merged[left_col].mean()),
        "mean_right": float(merged[right_col].mean()),
    }


def top_k_side_by_side(
    topic_long: pd.DataFrame,
    global_long: pd.DataFrame,
    naive_long: pd.DataFrame,
    *,
    k: int = 25,
    naive_rank_col: str = "naive_abs",
) -> pd.DataFrame:
    """Top-k by S_topic with global + naive ranks on the same gate."""
    merged = (
        topic_long.merge(global_long, on=["date", "person_id"], how="left")
        .merge(naive_long, on=["date", "person_id"], how="left")
    )
    top = merged.nlargest(k, "S_topic").reset_index(drop=True)
    top["rank_topic"] = np.arange(1, len(top) + 1)
    for value_col, rank_name in (
        ("S_global", "rank_global"),
        (naive_rank_col, "rank_naive_abs"),
    ):
        ranked = merged.assign(
            **{rank_name: merged[value_col].rank(ascending=False, method="min")}
        )
        top = top.merge(
            ranked[["date", "person_id", rank_name]],
            on=["date", "person_id"],
            how="left",
        )
    top["rank_lift_vs_global"] = top["rank_global"] - top["rank_topic"]
    top["rank_lift_vs_naive"] = top["rank_naive_abs"] - top["rank_topic"]
    return top


def run_compare(*, k: int = 25) -> dict[str, Any]:
    from eval_high_s_tail import topic_gate_for_presence

    presence_raw = load("gnb_deputy_presence")
    mentions = load("gnb_passport_mentions")
    gate = topic_gate_for_presence(mentions, presence_raw)

    s_global = align_to_presence(load("rpp_bayesian_global_gnb"), presence_raw)
    s_topic = align_to_presence(load("rpp_bayesian_passport_topic_gnb"), presence_raw)
    naive = align_naive_to_presence(load("rpp_deputy_norm"), presence_raw)

    topic_long = long_on_gate(s_topic, gate, value_name="S_topic")
    global_long = long_on_gate(s_global, gate, value_name="S_global")
    naive_signed = long_on_gate(naive, gate, value_name="naive_norm")
    naive_abs = naive_signed.assign(naive_abs=naive_signed["naive_norm"].abs())[
        ["date", "person_id", "naive_norm", "naive_abs"]
    ]

    pairs = {
        "naive_abs_vs_S_global": pair_topk_metrics(
            naive_abs, global_long, left_col="naive_abs", right_col="S_global", k=k
        ),
        "naive_abs_vs_S_topic": pair_topk_metrics(
            naive_abs, topic_long, left_col="naive_abs", right_col="S_topic", k=k
        ),
        "S_topic_vs_S_global": pair_topk_metrics(
            topic_long, global_long, left_col="S_topic", right_col="S_global", k=k
        ),
    }
    top = top_k_side_by_side(topic_long, global_long, naive_abs, k=k)

    # Document why sibling naive artifacts were skipped
    skipped = {
        "rpp_1610": "G00… person ids; 0 column overlap with GNB Bayesian",
        "rpp_1610_passport": "person×person matrix (38×147), not time×person",
    }

    return {
        "metrics": {
            "top_k": k,
            "n_Tx_days": int(gate.sum()),
            "n_gated_person_days": int(len(topic_long)),
            "pairs": pairs,
            "note": "interpret top_k / Jaccard; means are regression checks only",
        },
        "top_table": top,
        "method": {
            "naive": "rpp_deputy_norm (L2 column-norm of A−row-mean on gnb_deputy_presence)",
            "naive_rank": "|naive_norm| on T_x",
            "S_global": "rpp_bayesian_global_gnb",
            "S_topic": "rpp_bayesian_passport_topic_gnb",
            "gate": "passport topic calendar T_x (label-aligned)",
            "alignment": "calendar-date reindex for Bayes; row-position for frozen naive",
            "skipped_naive_artifacts": skipped,
        },
    }


def main() -> None:
    result = run_compare()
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
        logical_name="rpp_bayesian_compare_summary",
        script=__file__,
        description=(
            "Step 11 high-S tail: frozen naive rpp_deputy_norm vs Bayesian "
            "global/topic on T_x"
        ),
        parent_sources=[
            "rpp_deputy_norm",
            "rpp_bayesian_global_gnb",
            "rpp_bayesian_passport_topic_gnb",
            "gnb_passport_mentions",
        ],
    )
    print("Wrote:", path)
    print("method:", result["method"])
    print("pair metrics:")
    for name, m in result["metrics"]["pairs"].items():
        print(
            f"  {name}: overlap={m['top_k_overlap']}/{m['top_k']} "
            f"jaccard={m['top_k_jaccard']:.3f}"
        )
    print("top-5 by S_topic:")
    cols = [
        "date",
        "person_id",
        "S_topic",
        "S_global",
        "naive_norm",
        "rank_topic",
        "rank_global",
        "rank_naive_abs",
    ]
    print(top[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
