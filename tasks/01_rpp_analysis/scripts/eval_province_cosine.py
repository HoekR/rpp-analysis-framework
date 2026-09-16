"""Intergewestelijke cosine on decay Bayesian RPP (Step 8).

Source: republic_delegates_data attendance/delegates 1610–1630 (not thin
gnb_deputies_info). Builds wide presence → decay S → mean gewest–time →
pairwise cosine. No president masking (Step 9).

Normalizes provincie typo Overijsel → Overijssel at load time.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_io import load, save_parquet, save_semi_structured

_SCRIPTS = Path(__file__).resolve().parent

PROVINCE_TYPO_FIX = {"Overijsel": "Overijssel"}
NON_GEWEST_LABELS = frozenset({"Unknown", "?", "nan", "None", ""})


def _load_rpp_bayes():
    script = _SCRIPTS / "rpp_bayes.py"
    spec = importlib.util.spec_from_file_location("rpp_bayes", script)
    if spec is None or spec.loader is None:
        raise ImportError(script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def normalize_provincie(series: pd.Series) -> tuple[pd.Series, int]:
    """Fix known province typos; return (series, n_replacements)."""
    s = series.astype(str)
    n = int(s.isin(PROVINCE_TYPO_FIX).sum())
    return s.replace(PROVINCE_TYPO_FIX), n


def is_gewest_label(label: object) -> bool:
    return str(label) not in NON_GEWEST_LABELS


def person_province_map(
    delegates: list[dict[str, Any]] | pd.DataFrame,
    attendance: pd.DataFrame | None = None,
) -> tuple[pd.Series, dict[str, Any]]:
    """id (str) → provincie from delegates, filled from attendance if needed."""
    df = pd.DataFrame(delegates) if not isinstance(delegates, pd.DataFrame) else delegates.copy()
    col = "provincie" if "provincie" in df.columns else "province"
    if "id" not in df.columns or col not in df.columns:
        raise ValueError("delegates must have id and provincie/province")
    prov, n_typo_d = normalize_provincie(df[col])
    mapped = (
        df.assign(id=df["id"].astype(str), provincie=prov)
        .drop_duplicates(subset=["id"], keep="first")
        .set_index("id")["provincie"]
    )
    n_typo_a = 0
    if attendance is not None and len(attendance):
        a = attendance.copy()
        a["id"] = a["id"].astype(str)
        ap, n_typo_a = normalize_provincie(a["provincie"])
        a = a.assign(provincie=ap)
        from_att = a.drop_duplicates(subset=["id"], keep="first").set_index("id")["provincie"]
        mapped = mapped.combine_first(from_att)
    meta = {
        "n_typo_overijsel_delegates": n_typo_d,
        "n_typo_overijsel_attendance_rows": n_typo_a,
        "n_mapped_ids": int(mapped.shape[0]),
    }
    return mapped, meta


def clean_attendance_dates(attendance: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Normalize date strings; strip trailing .N artifacts (e.g. 1616-06-07.1)."""
    a = attendance.copy()
    raw = a["date"].astype(str)
    cleaned = raw.str.replace(r"^(\d{4}-\d{2}-\d{2})\.\d+$", r"\1", regex=True)
    n_fix = int((cleaned != raw).sum())
    ok = cleaned.str.match(r"^\d{4}-\d{2}-\d{2}$")
    n_drop = int((~ok).sum())
    a = a.loc[ok].copy()
    a["date"] = cleaned.loc[ok].to_numpy()
    return a, n_fix + n_drop


def attendance_to_presence(attendance: pd.DataFrame) -> pd.DataFrame:
    """Wide binary presence: index=date (str), columns=id; NaN before first day."""
    a, _ = clean_attendance_dates(attendance)
    a["id"] = a["id"].astype(str)
    # every row is an attendance event (delegate 1 = ordinary, 2 = president day)
    pivot = (
        a.assign(_one=1)
        .pivot_table(index="date", columns="id", values="_one", aggfunc="max", fill_value=0)
        .sort_index()
        .astype(float)
    )
    started = pivot.cumsum(axis=0) > 0
    return pivot.where(started)


def attendance_to_president_mask(attendance: pd.DataFrame, presence: pd.DataFrame) -> pd.DataFrame:
    """Boolean president matrix aligned to presence (for Step 9; unused in Step 8)."""
    a, _ = clean_attendance_dates(attendance)
    a["id"] = a["id"].astype(str)
    chair = a.loc[a["president"].astype(int) == 1]
    if chair.empty:
        return pd.DataFrame(False, index=presence.index, columns=presence.columns)
    piv = (
        chair.assign(_one=True)
        .pivot_table(index="date", columns="id", values="_one", aggfunc="max", fill_value=False)
    )
    return (
        piv.reindex(index=presence.index, columns=presence.columns)
        .fillna(False)
        .astype(bool)
    )


def gewest_time_profile(
    surprise: pd.DataFrame,
    province_of: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Mean S per gewest per day over persons with a known province."""
    s = surprise.copy()
    s.columns = s.columns.astype(str)
    mapped = province_of.reindex(s.columns).dropna()
    mapped = mapped[mapped.map(is_gewest_label)]
    n_persons = int(s.shape[1])
    n_mapped = int(mapped.shape[0])
    n_excluded_non_gewest = int(
        province_of.reindex(s.columns).dropna().map(lambda x: not is_gewest_label(x)).sum()
    )
    if n_mapped == 0:
        raise ValueError("no person columns overlap province map")

    sub = s.loc[:, mapped.index]
    grouped = sub.T.groupby(mapped).mean().T
    grouped = grouped.sort_index(axis=1)

    coverage = {
        "n_persons_in_S": n_persons,
        "n_mapped_persons": n_mapped,
        "n_excluded_non_gewest": n_excluded_non_gewest,
        "coverage_frac": n_mapped / n_persons if n_persons else 0.0,
        "n_gewesten": int(grouped.shape[1]),
        "gewesten": list(grouped.columns.astype(str)),
        "persons_per_gewest": mapped.value_counts().sort_index().to_dict(),
        "n_days": int(grouped.shape[0]),
    }
    return grouped, coverage


def pairwise_cosine(profiles: pd.DataFrame) -> pd.DataFrame:
    """Pairwise cosine between columns (gewest–time vectors)."""
    x = profiles.to_numpy(dtype=float)
    x = np.nan_to_num(x, nan=0.0)
    norms = np.linalg.norm(x, axis=0)
    norms = np.where(norms == 0.0, np.nan, norms)
    dots = x.T @ x
    denom = np.outer(norms, norms)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = dots / denom
    labels = profiles.columns.astype(str)
    return pd.DataFrame(cos, index=labels, columns=labels)


def offdiag_pairs(cosine: pd.DataFrame) -> list[dict[str, Any]]:
    labs = list(cosine.index.astype(str))
    rows: list[dict[str, Any]] = []
    for i, a in enumerate(labs):
        for b in labs[i + 1 :]:
            val = cosine.loc[a, b]
            if pd.isna(val):
                continue
            rows.append({"gewest_a": a, "gewest_b": b, "cosine": float(val)})
    return rows


def top_pairs(cosine: pd.DataFrame, k: int = 5) -> dict[str, list[dict[str, Any]]]:
    rows = offdiag_pairs(cosine)
    high = sorted(rows, key=lambda r: r["cosine"], reverse=True)[:k]
    low = sorted(rows, key=lambda r: r["cosine"])[:k]
    return {"highest": high, "lowest": low}


def run_eval(
    *,
    top_k: int = 5,
    save_intermediates: bool = False,
    mask_presidents: bool = False,
) -> dict[str, Any]:
    rpp = _load_rpp_bayes()
    attendance = pd.DataFrame(load("attendance_1610_1630"))
    attendance, n_date_fix = clean_attendance_dates(attendance)
    delegates = load("delegates_1610_1630")
    province_of, typo_meta = person_province_map(delegates, attendance)
    typo_meta["n_date_string_fixes"] = n_date_fix
    presence = attendance_to_presence(attendance)
    is_pres = (
        attendance_to_president_mask(attendance, presence) if mask_presidents else None
    )
    n_chair = int(is_pres.to_numpy().sum()) if is_pres is not None else 0
    surprise = rpp.compute_bayesian_rpp(
        presence,
        memory="decay",
        is_president=is_pres,
        mask_presidents=mask_presidents,
    )

    if save_intermediates and not mask_presidents:
        p_pres = presence.copy()
        p_pres.index = p_pres.index.astype(str)
        s_out = surprise.copy()
        s_out.index = s_out.index.astype(str)
        save_parquet(
            p_pres,
            logical_name="presence_delegates_1610_1630",
            script=__file__,
            description="Wide presence from attendance_1610_1630",
            parent_sources=["attendance_1610_1630"],
        )
        save_parquet(
            s_out,
            logical_name="rpp_bayesian_global_delegates_1610",
            script=__file__,
            description="Decay Bayesian S on delegates attendance (unmasked)",
            parent_sources=["attendance_1610_1630", "presence_delegates_1610_1630"],
        )
    elif save_intermediates and mask_presidents:
        s_out = surprise.copy()
        s_out.index = s_out.index.astype(str)
        save_parquet(
            s_out,
            logical_name="rpp_bayesian_masked_delegates_1610",
            script=__file__,
            description="Decay Bayesian S with mask_presidents=True",
            parent_sources=["attendance_1610_1630", "presence_delegates_1610_1630"],
        )

    profiles, coverage = gewest_time_profile(surprise, province_of)
    coverage = {**coverage, **typo_meta, "n_president_person_days": n_chair}
    cosine = pairwise_cosine(profiles)
    off = cosine.to_numpy(dtype=float).copy()
    np.fill_diagonal(off, np.nan)
    pairs = top_pairs(cosine, k=top_k)
    return {
        "profiles": profiles,
        "cosine": cosine,
        "coverage": coverage,
        "mean_offdiag_cosine": float(np.nanmean(off)),
        "pair_extremes": pairs,
        "method": {
            "source": "attendance_1610_1630 + delegates_1610_1630",
            "memory": "decay",
            "mask_presidents": mask_presidents,
            "province_typo_fix": "Overijsel→Overijssel",
            "aggregation": "mean S over mapped persons → gewest–time; pairwise cosine",
        },
    }


def cosine_delta(masked: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """masked − baseline on shared gewest labels."""
    labs = sorted(set(masked.index.astype(str)) & set(baseline.index.astype(str)))
    m = masked.reindex(index=labs, columns=labs)
    b = baseline.reindex(index=labs, columns=labs)
    return m - b


def _load_cosine_matrix(logical_name: str) -> pd.DataFrame:
    df = load(logical_name)
    if "gewest" in df.columns:
        return df.set_index("gewest")
    return df


def main_step8() -> None:
    result = run_eval(save_intermediates=True, mask_presidents=False)
    cos = result["cosine"]
    cos_save = cos.reset_index(names="gewest")
    p_cos = save_parquet(
        cos_save,
        logical_name="rpp_province_cosine_global",
        script=__file__,
        description="Pairwise gewest cosine on decay S from attendance_1610_1630 (unmasked)",
        parent_sources=[
            "attendance_1610_1630",
            "delegates_1610_1630",
            "rpp_bayesian_global_delegates_1610",
        ],
    )
    summary = {
        "method": result["method"],
        "coverage": result["coverage"],
        "mean_offdiag_cosine": result["mean_offdiag_cosine"],
        "pair_extremes": result["pair_extremes"],
        "cosine_matrix": cos_save.to_dict(orient="records"),
        "output": str(p_cos),
    }
    p_sum = save_semi_structured(
        [summary],
        logical_name="rpp_province_cosine_global_summary",
        script=__file__,
        description="Coverage + pair extremes for province cosine (delegates release)",
        parent_sources=["rpp_province_cosine_global"],
    )
    print("Wrote:", p_cos)
    print("Wrote:", p_sum)
    print("coverage:", result["coverage"])
    print("mean_offdiag_cosine:", result["mean_offdiag_cosine"])
    print("highest:", result["pair_extremes"]["highest"][:3])
    print("lowest:", result["pair_extremes"]["lowest"][:3])


def main_step9() -> None:
    result = run_eval(save_intermediates=True, mask_presidents=True)
    cos_m = result["cosine"]
    cos_g = _load_cosine_matrix("rpp_province_cosine_global")
    delta = cosine_delta(cos_m, cos_g)
    off_d = delta.to_numpy(dtype=float).copy()
    np.fill_diagonal(off_d, np.nan)

    cos_save = cos_m.reset_index(names="gewest")
    delta_save = delta.reset_index(names="gewest")
    p_cos = save_parquet(
        cos_save,
        logical_name="rpp_province_cosine_masked",
        script=__file__,
        description="Pairwise gewest cosine on decay S with mask_presidents=True",
        parent_sources=[
            "attendance_1610_1630",
            "rpp_bayesian_masked_delegates_1610",
            "rpp_province_cosine_global",
        ],
    )
    p_delta = save_parquet(
        delta_save,
        logical_name="rpp_province_cosine_delta",
        script=__file__,
        description="Cosine delta: masked − global (Step 9 vs Step 8)",
        parent_sources=["rpp_province_cosine_masked", "rpp_province_cosine_global"],
    )
    delta_pairs = offdiag_pairs(delta)
    biggest_up = sorted(delta_pairs, key=lambda r: r["cosine"], reverse=True)[:5]
    biggest_down = sorted(delta_pairs, key=lambda r: r["cosine"])[:5]
    summary = {
        "method": result["method"],
        "coverage": result["coverage"],
        "mean_offdiag_cosine_masked": result["mean_offdiag_cosine"],
        "mean_offdiag_cosine_global": float(
            np.nanmean(
                np.where(
                    np.eye(len(cos_g), dtype=bool),
                    np.nan,
                    cos_g.reindex(index=cos_m.index, columns=cos_m.columns).to_numpy(
                        dtype=float
                    ),
                )
            )
        ),
        "mean_offdiag_delta": float(np.nanmean(off_d)),
        "pair_extremes_masked": result["pair_extremes"],
        "delta_extremes": {"largest_increase": biggest_up, "largest_decrease": biggest_down},
        "cosine_matrix": cos_save.to_dict(orient="records"),
        "outputs": {"masked": str(p_cos), "delta": str(p_delta)},
    }
    p_sum = save_semi_structured(
        [summary],
        logical_name="rpp_province_cosine_masked_summary",
        script=__file__,
        description="Masked province cosine + Δ vs Step 8 global",
        parent_sources=["rpp_province_cosine_masked", "rpp_province_cosine_delta"],
    )
    print("Wrote:", p_cos)
    print("Wrote:", p_delta)
    print("Wrote:", p_sum)
    print("coverage:", result["coverage"])
    print("mean_offdiag_cosine_masked:", result["mean_offdiag_cosine"])
    print("mean_offdiag_delta:", summary["mean_offdiag_delta"])
    print("delta up:", biggest_up[:3])
    print("delta down:", biggest_down[:3])


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Province cosine Step 8/9")
    parser.add_argument(
        "--step",
        type=int,
        choices=[8, 9],
        default=8,
        help="8=unmasked global (default), 9=president-masked + Δ",
    )
    args = parser.parse_args()
    if args.step == 9:
        main_step9()
    else:
        main_step8()


if __name__ == "__main__":
    main()
