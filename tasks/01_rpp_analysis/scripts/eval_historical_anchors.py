"""Historical anchors for high-S person-days (Step 12).

Joins Step 10 top-k (person_id, date, S ranks) to:
  - display names from gnb_persons_id_name
  - province: gnb_deputies_info, then name-match to delegates_1610_1630
  - passport-day resolution context from gnb_passport_mentions
  - whether the person is tagged in that day's resolution text

Interpretive aid only — does not recompute S.
"""

from __future__ import annotations

import html
import re
from collections import defaultdict
from typing import Any

import pandas as pd

from data_io import load, save_semi_structured

_PERSON_TAG = re.compile(r'<persoon idnr="(\d+)">([^<]*)</persoon>', re.I)
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_STOP = frozenset({"van", "de", "der", "den", "het", "tot", "en", "heer"})
_PROVINCE_TYPO = {"Overijsel": "Overijssel"}
_NAME_SPLIT = re.compile(r"\s+-\s+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_HEER_VAN = re.compile(r"\bheer van\b.*")


def strip_resolution_html(text: str, max_chars: int = 420) -> str:
    """Plain-text excerpt of a resolution paragraph."""
    if not text:
        return ""
    cleaned = _PERSON_TAG.sub(r"\2", str(text))
    cleaned = _TAG.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _WS.sub(" ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def person_name_map() -> dict[str, str]:
    names = load("gnb_persons_id_name")
    if not isinstance(names, pd.DataFrame):
        names = pd.DataFrame(names)
    id_col = "id" if "id" in names.columns else names.columns[0]
    name_col = "name" if "name" in names.columns else names.columns[1]
    return {
        str(i): " ".join(str(n).split())
        for i, n in zip(names[id_col], names[name_col], strict=False)
    }


def _norm_prov(label: object) -> str | None:
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return None
    s = str(label).strip()
    if not s or s.lower() in {"nan", "none", "?"}:
        return None
    return _PROVINCE_TYPO.get(s, s)


def _name_tokens(text: str) -> list[str]:
    s = str(text).lower()
    s = _HEER_VAN.sub("", s)
    s = _NON_ALPHA.sub(" ", s)
    return [t for t in s.split() if t and t not in _STOP]


def _gnb_surname_given(name: str) -> tuple[list[str], list[str]]:
    """Parse ``Surname - Given…`` display names from gnb_persons_id_name."""
    parts = _NAME_SPLIT.split(str(name), maxsplit=1)
    if len(parts) == 2:
        sur, giv = parts
        giv = _NAME_SPLIT.split(giv, maxsplit=1)[0]
        return _name_tokens(sur), _name_tokens(giv)
    return _name_tokens(name), []


def deputies_province_map() -> dict[str, str]:
    rows = load("gnb_deputies_info")
    if isinstance(rows, pd.DataFrame):
        rows = rows.to_dict(orient="records")
    out: dict[str, str] = {}
    for row in rows:
        pid = str(row.get("id", ""))
        prov = _norm_prov(row.get("province") or row.get("provincie"))
        if pid and prov:
            out[pid] = prov
    return out


def delegates_name_province_index(
    delegates: list[dict[str, Any]] | pd.DataFrame,
) -> dict[str, list[tuple[list[str], str, str]]]:
    """Surname-token → [(name_tokens, provincie, delegate_id), …]."""
    df = pd.DataFrame(delegates) if not isinstance(delegates, pd.DataFrame) else delegates
    col = "provincie" if "provincie" in df.columns else "province"
    idx: dict[str, list[tuple[list[str], str, str]]] = defaultdict(list)
    for _, row in df.iterrows():
        toks = _name_tokens(str(row.get("delegate_name", "")))
        prov = _norm_prov(row.get(col))
        did = str(row.get("id", ""))
        if not toks or not prov:
            continue
        entry = (toks, prov, did)
        for t in toks:
            if len(t) >= 3:
                idx[t].append(entry)
    return idx


def match_delegate_province(
    name: str,
    index: dict[str, list[tuple[list[str], str, str]]],
    *,
    min_score: float = 1.75,
) -> tuple[str | None, str | None]:
    """Return (provincie, match_kind) via given+surname or unique-surname fallback."""
    sur, giv = _gnb_surname_given(name)
    if not sur:
        return None, None
    cands: dict[str, tuple[float, str]] = {}
    for key in sur:
        if len(key) < 3:
            continue
        for toks, prov, did in index.get(key, []):
            sur_ov = set(sur) & set(toks)
            if not sur_ov:
                continue
            score = float(len(sur_ov))
            if sur[-1] in toks:
                score += 0.5
            for g in giv:
                if g in toks:
                    score += 1.0
                elif len(g) > 1 and any(t == g[0] and len(t) == 1 for t in toks):
                    score += 0.75  # abbreviated given name (A. de Manmaker)
            prev = cands.get(did)
            if prev is None or score > prev[0]:
                cands[did] = (score, prov)
    if cands:
        _best_id, (best_score, best_prov) = max(cands.items(), key=lambda kv: kv[1][0])
        if best_score >= min_score:
            return best_prov, "delegates_name_match"

    # Surname token unique across delegates release → same gewest
    key = sur[-1]
    if len(key) >= 4:
        provs = {prov for toks, prov, _did in index.get(key, []) if key in toks}
        if len(provs) == 1:
            return next(iter(provs)), "delegates_surname_unique"
    return None, None


def province_map(names_by_pid: dict[str, str] | None = None) -> tuple[dict[str, str], dict[str, str]]:
    """person_id → province; second dict is provenance per id."""
    out = deputies_province_map()
    source = {pid: "gnb_deputies_info" for pid in out}
    delegates = load("delegates_1610_1630")
    index = delegates_name_province_index(delegates)
    names_by_pid = names_by_pid or {}
    for pid, name in names_by_pid.items():
        if pid in out or not name:
            continue
        prov, kind = match_delegate_province(name, index)
        if prov and kind:
            out[pid] = prov
            source[pid] = kind
    return out, source


def names_in_text(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for pid, name in _PERSON_TAG.findall(str(text)):
        found[pid] = " ".join(name.split())
    return found


def day_context(mentions: pd.DataFrame, date: str) -> dict[str, Any]:
    """Unique passport resolutions on a calendar date."""
    sub = mentions[mentions["date"].astype(str) == str(date)]
    if sub.empty:
        return {
            "n_mention_rows": 0,
            "n_resolutions": 0,
            "volgnr": [],
            "excerpt": "",
            "mentioned_ids": {},
        }
    # One row per person tagged in flat table; collapse by volgnr
    by_res: list[dict[str, Any]] = []
    mentioned: dict[str, str] = {}
    for volgnr, grp in sub.groupby("volgnr", sort=True):
        text = str(grp["resolution_text"].iloc[0])
        mentioned.update(names_in_text(text))
        by_res.append(
            {
                "volgnr": int(volgnr) if pd.notna(volgnr) else None,
                "excerpt": strip_resolution_html(text),
            }
        )
    primary = by_res[0]["excerpt"] if by_res else ""
    return {
        "n_mention_rows": int(len(sub)),
        "n_resolutions": int(len(by_res)),
        "volgnr": [r["volgnr"] for r in by_res],
        "excerpt": primary,
        "resolutions": by_res,
        "mentioned_ids": mentioned,
    }


def load_top_person_days(logical_name: str = "rpp_high_s_tail_eval") -> list[dict[str, Any]]:
    rows = load(logical_name)
    for rec in rows:
        if rec.get("kind") == "top_person_days":
            return list(rec["rows"])
    raise ValueError(f"no top_person_days in {logical_name}")


def build_anchors(k: int | None = None) -> pd.DataFrame:
    tops = load_top_person_days()
    if k is not None:
        tops = tops[:k]
    names = person_name_map()
    needed = {str(r["person_id"]): names.get(str(r["person_id"])) for r in tops}
    provinces, province_src = province_map(needed)
    mentions = load("gnb_passport_mentions")
    if not isinstance(mentions, pd.DataFrame):
        mentions = pd.DataFrame(mentions)

    # Cache day context once per date
    dates = sorted({str(r["date"]) for r in tops})
    ctx_by_date = {d: day_context(mentions, d) for d in dates}

    out_rows: list[dict[str, Any]] = []
    for r in tops:
        pid = str(r["person_id"])
        date = str(r["date"])
        ctx = ctx_by_date[date]
        mentioned = pid in ctx["mentioned_ids"]
        out_rows.append(
            {
                "rank_topic": r.get("rank_topic"),
                "date": date,
                "person_id": pid,
                "name": names.get(pid),
                "province": provinces.get(pid),
                "province_source": province_src.get(pid),
                "S_topic": r.get("S_topic"),
                "S_global": r.get("S_global"),
                "rank_global": r.get("rank_global"),
                "rank_lift": r.get("rank_lift"),
                "A_minus_E": r.get("A_minus_E"),
                "mentioned_in_resolution": mentioned,
                "name_in_resolution": ctx["mentioned_ids"].get(pid),
                "n_resolutions_that_day": ctx["n_resolutions"],
                "volgnr": ctx["volgnr"],
                "resolution_excerpt": ctx["excerpt"],
            }
        )
    return pd.DataFrame(out_rows)


def run_anchors(k: int = 25) -> dict[str, Any]:
    table = build_anchors(k=k)
    n_named = int(table["name"].notna().sum())
    n_mentioned = int(table["mentioned_in_resolution"].sum())
    n_province = int(table["province"].notna().sum())
    src_counts = (
        table["province_source"].dropna().value_counts().astype(int).to_dict()
        if "province_source" in table.columns
        else {}
    )
    return {
        "table": table,
        "coverage": {
            "k": int(len(table)),
            "named": n_named,
            "named_frac": n_named / max(len(table), 1),
            "mentioned_in_resolution": n_mentioned,
            "province": n_province,
            "province_frac": n_province / max(len(table), 1),
            "province_by_source": src_counts,
            "unique_dates": int(table["date"].nunique()),
        },
        "method": {
            "source_tail": "rpp_high_s_tail_eval",
            "names": "gnb_persons_id_name",
            "province": (
                "gnb_deputies_info → delegates_1610_1630 name match "
                "(+ surname-unique fallback); Overijsel→Overijssel"
            ),
            "context": "gnb_passport_mentions day excerpt + person-tag match",
        },
    }


def main() -> None:
    result = run_anchors(k=25)
    table = result["table"]
    records = [
        {"kind": "coverage", "method": result["method"], "coverage": result["coverage"]},
        {"kind": "anchors", "rows": table.to_dict(orient="records")},
        {
            "kind": "by_date",
            "rows": (
                table.groupby("date", sort=True)
                .agg(
                    n_persons=("person_id", "count"),
                    names=("name", lambda s: [x for x in s if pd.notna(x)]),
                    excerpt=("resolution_excerpt", "first"),
                )
                .reset_index()
                .to_dict(orient="records")
            ),
        },
    ]
    path = save_semi_structured(
        records,
        logical_name="rpp_high_s_historical_anchors",
        script=__file__,
        description="Step 12 historical anchors: names + passport-day context for high-S tail",
        parent_sources=[
            "rpp_high_s_tail_eval",
            "gnb_persons_id_name",
            "gnb_passport_mentions",
            "gnb_deputies_info",
            "delegates_1610_1630",
        ],
    )
    print("Wrote:", path)
    print("coverage:", result["coverage"])
    cols = [
        "rank_topic",
        "date",
        "person_id",
        "name",
        "province",
        "province_source",
        "S_topic",
        "rank_lift",
        "mentioned_in_resolution",
    ]
    print(table[cols].to_string(index=False))


if __name__ == "__main__":
    main()
