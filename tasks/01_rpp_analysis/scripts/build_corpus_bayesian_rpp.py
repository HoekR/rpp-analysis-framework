"""Build and save topic-calendar Bayesian RPP matrices (production gate).

Writes via data_io:
  - rpp_bayesian_global_gnb
  - rpp_bayesian_passport_topic_gnb
  - rpp_bayesian_passport_pilot_summary
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import load, save_parquet, save_semi_structured

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from corpus_subject_pilot import (  # noqa: E402
    _presence_period_frame,
    passport_topic_days,
    run_pilot,
)


def _load_rpp_bayes():
    script = _SCRIPTS / "rpp_bayes.py"
    spec = importlib.util.spec_from_file_location("rpp_bayes", script)
    if spec is None or spec.loader is None:
        raise ImportError(script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    rpp = _load_rpp_bayes()
    presence = _presence_period_frame(load("gnb_deputy_presence"))
    mentions = load("gnb_passport_mentions")
    topic = passport_topic_days(mentions, presence.index)

    s_global = rpp.compute_bayesian_rpp(presence)
    s_topic = rpp.compute_bayesian_rpp_subject(presence, topic)

    for df in (s_global, s_topic):
        # Keep calendar dates (not RangeIndex) so eval alignment is label-safe
        df.index = df.index.astype(str)

    p_global = save_parquet(
        s_global,
        logical_name="rpp_bayesian_global_gnb",
        script=__file__,
        description="Global Bayesian KL RPP on gnb_deputy_presence",
        parent_sources=["gnb_deputy_presence"],
    )
    p_topic = save_parquet(
        s_topic,
        logical_name="rpp_bayesian_passport_topic_gnb",
        script=__file__,
        description="Subject-gated Bayesian RPP on passport topic calendar T_x",
        parent_sources=["gnb_deputy_presence", "gnb_passport_mentions"],
    )

    pilot = run_pilot(top_n=15)
    topic_np = topic.to_numpy()
    summary_doc = {
        "decision": pilot["decision"],
        "presence_shape": list(pilot["presence_shape"]),
        "date_range": list(pilot["date_range"]),
        "n_topic_Tx": pilot["n_topic_Tx"],
        "n_id_overlap": pilot["n_id_overlap"],
        "assumptions": pilot["assumptions"],
        "open_questions": pilot["open_questions"],
        "summary_topic": json.loads(
            pilot["summary_topic"].reset_index().to_json(orient="records")
        ),
        "summary_person": json.loads(
            pilot["summary_person"].reset_index().to_json(orient="records")
        ),
        "outputs": {
            "rpp_bayesian_global_gnb": str(p_global),
            "rpp_bayesian_passport_topic_gnb": str(p_topic),
        },
        "topic_gate_stats": {
            "n_Tx": int(topic.sum()),
            "mean_S_topic": float(np.nanmean(s_topic.to_numpy())),
            "mean_S_global": float(np.nanmean(s_global.to_numpy())),
            "mean_S_topic_on_Tx": float(np.nanmean(s_topic.to_numpy()[topic_np])),
            "mean_S_global_on_Tx": float(np.nanmean(s_global.to_numpy()[topic_np])),
        },
    }
    p_sum = save_semi_structured(
        [summary_doc],
        logical_name="rpp_bayesian_passport_pilot_summary",
        script=__file__,
        description="Pilot summary topic vs person-linked",
        parent_sources=["rpp_bayesian_passport_topic_gnb"],
    )

    print("Wrote:")
    print(" ", p_global)
    print(" ", p_topic)
    print(" ", p_sum)
    print("topic_gate_stats:", summary_doc["topic_gate_stats"])


if __name__ == "__main__":
    main()
