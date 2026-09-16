"""Bayesian Residual Presence Profile (KL surprise) — reference implementation.

See docs/RPP_BAYESIAN_FRAMEWORK.md for the formal specification.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import betaln, psi

EPS = 1e-9


def beta_kl(
    alpha_post: np.ndarray | float,
    beta_post: np.ndarray | float,
    alpha_prior: np.ndarray | float,
    beta_prior: np.ndarray | float,
) -> np.ndarray | float:
    """Kullback–Leibler divergence KL(Beta(post) || Beta(prior))."""
    a1 = np.asarray(alpha_post, dtype=float)
    b1 = np.asarray(beta_post, dtype=float)
    a0 = np.asarray(alpha_prior, dtype=float)
    b0 = np.asarray(beta_prior, dtype=float)
    kl = (
        betaln(a0, b0)
        - betaln(a1, b1)
        + (a1 - a0) * psi(a1)
        + (b1 - b0) * psi(b1)
        - (a1 + b1 - a0 - b0) * psi(a1 + b1)
    )
    return np.maximum(kl, 0.0)


def _ensure_period_index(presence: pd.DataFrame) -> pd.DataFrame:
    out = presence.copy()
    if not isinstance(out.index, pd.PeriodIndex):
        out.index = pd.PeriodIndex(out.index.astype(str), freq="D")
    elif out.index.freq is None or str(out.index.freq) != "D":
        out.index = pd.PeriodIndex(out.index, freq="D")
    return out


def _assembly_rate_before(
    values: np.ndarray,
    t: int,
    exclude_j: int,
    gate: np.ndarray | None = None,
) -> float:
    """Empirical assembly presence rate on gated days in [0, t), excluding column exclude_j."""
    if t <= 0:
        return 0.5
    if gate is None:
        rows = values[:t, :]
    else:
        idx = np.flatnonzero(gate[:t])
        if idx.size == 0:
            return 0.5
        rows = values[idx, :]
    mask = np.ones(rows.shape[1], dtype=bool)
    mask[exclude_j] = False
    other = rows[:, mask]
    flat = other[np.isfinite(other)]
    if flat.size == 0:
        return 0.5
    return float(np.mean(flat))


def _province_rate_before(
    values: np.ndarray,
    t: int,
    exclude_j: int,
    province_codes: np.ndarray,
    gate: np.ndarray | None = None,
) -> float:
    """Pre-hoc presence rate of province-mates on [0, t), excluding exclude_j.

    Sensitivity-only baseline (not product default). Falls back to assembly-wide
    rate when no finite mate observations exist yet.
    """
    if t <= 0:
        return _assembly_rate_before(values, t, exclude_j, gate=gate)
    code = province_codes[exclude_j]
    if code < 0:
        return _assembly_rate_before(values, t, exclude_j, gate=gate)
    if gate is None:
        rows = values[:t, :]
    else:
        idx = np.flatnonzero(gate[:t])
        if idx.size == 0:
            return _assembly_rate_before(values, t, exclude_j, gate=gate)
        rows = values[idx, :]
    mate = (province_codes >= 0) & (province_codes == code)
    mate[exclude_j] = False
    if not np.any(mate):
        return _assembly_rate_before(values, t, exclude_j, gate=gate)
    other = rows[:, mate]
    flat = other[np.isfinite(other)]
    if flat.size == 0:
        return _assembly_rate_before(values, t, exclude_j, gate=gate)
    return float(np.mean(flat))


def _encode_provinces(
    columns: pd.Index,
    province_of: pd.Series | dict[str, str] | None,
) -> np.ndarray:
    """Map each column to an integer province code; -1 = unknown / unmapped."""
    n = len(columns)
    codes = np.full(n, -1, dtype=int)
    if province_of is None:
        return codes
    if isinstance(province_of, dict):
        mapping = {str(k): str(v) for k, v in province_of.items()}
    else:
        mapping = {
            str(k): str(v)
            for k, v in province_of.dropna().astype(str).items()
        }
    labels = sorted({v for v in mapping.values() if v})
    label_to_code = {lab: i for i, lab in enumerate(labels)}
    for j, col in enumerate(columns.astype(str)):
        lab = mapping.get(col)
        if lab is not None and lab in label_to_code:
            codes[j] = label_to_code[lab]
    return codes


def _baseline_params(
    rate: float,
    strength: float,
    *,
    laplace: bool = False,
) -> tuple[float, float]:
    if laplace:
        return 1.0, 1.0
    r = float(np.clip(rate, EPS, 1.0 - EPS))
    alpha0 = r * strength + EPS
    beta0 = (1.0 - r) * strength + EPS
    return alpha0, beta0


def _as_day_gate(
    subject_days: pd.Series | pd.Index | np.ndarray | list,
    index: pd.PeriodIndex,
) -> np.ndarray:
    """Boolean gate length len(index): True on subject/event days."""
    if isinstance(subject_days, pd.Series):
        s = subject_days.copy()
        if not isinstance(s.index, pd.PeriodIndex):
            s.index = pd.PeriodIndex(s.index.astype(str), freq="D")
        aligned = s.reindex(index).fillna(False).astype(bool)
        return aligned.to_numpy()
    if isinstance(subject_days, (pd.Index, pd.PeriodIndex)):
        days = pd.PeriodIndex(subject_days.astype(str), freq="D")
        return index.isin(days).to_numpy()
    arr = np.asarray(subject_days)
    if arr.dtype == bool or set(np.unique(arr)).issubset({0, 1, True, False}):
        if len(arr) != len(index):
            raise ValueError("boolean subject_days must match presence index length")
        return arr.astype(bool)
    days = pd.PeriodIndex([str(x) for x in arr], freq="D")
    return index.isin(days).to_numpy()


def compute_bayesian_rpp(
    presence: pd.DataFrame,
    *,
    memory: Literal["window", "decay"] = "decay",
    window: int = 365,
    gamma: float = 0.99,
    is_president: pd.DataFrame | None = None,
    mask_presidents: bool = False,
    baseline: Literal["global_assembly", "laplace", "province"] = "global_assembly",
    baseline_strength: float = 2.0,
    province_of: pd.Series | dict[str, str] | None = None,
    active_days: pd.Series | pd.Index | np.ndarray | list | None = None,
) -> pd.DataFrame:
    """Compute Bayesian RPP surprise S_i,t = KL(Posterior || Prior) per person-day.

    Parameters
    ----------
    presence :
        Binary (0/1) presence matrix indexed by ``pd.PeriodIndex`` (daily).
        Use NaN for days before an individual enters the assembly (late entrants).
    memory :
        ``"decay"`` — exponential decay of Beta pseudo-counts by ``gamma`` (library default).
        ``"window"`` — sliding window of length ``window`` (kept for naive-RPP comparison).
    is_president :
        Optional boolean matrix, same shape as ``presence``. Chair-days are skipped
        when ``mask_presidents=True`` (opt-in).
    baseline :
        ``"global_assembly"`` (Optie 3, product default), ``"laplace"`` (Optie 1
        sensitivity), or ``"province"`` (province-mate rate — **sensitivity only**,
        not a causal product default; see framework §3.2).
    province_of :
        Required when ``baseline="province"``: person id → province label.
        Rate uses only pre-hoc province-mates on ``[0, t_start)``; falls back to
        global assembly if no mate history exists.
    active_days :
        Optional gate: updates and surprise only on these days (subject calendar).
        On inactive days the Beta state is frozen (no calendar decay) and ``S=0``.
    """
    if memory not in {"window", "decay"}:
        raise ValueError("memory must be 'window' or 'decay'")
    if baseline not in {"global_assembly", "laplace", "province"}:
        raise ValueError("baseline must be 'global_assembly', 'laplace', or 'province'")
    if baseline == "province" and province_of is None:
        raise ValueError("province_of is required when baseline='province'")
    if window < 1:
        raise ValueError("window must be >= 1")
    if not (0.0 < gamma <= 1.0):
        raise ValueError("gamma must be in (0, 1]")

    presence = _ensure_period_index(presence)
    if is_president is not None:
        is_president = _ensure_period_index(is_president)
        if is_president.shape != presence.shape or not is_president.columns.equals(
            presence.columns
        ):
            raise ValueError("is_president must match presence shape and columns")
        is_president = is_president.reindex(index=presence.index, columns=presence.columns)

    values = presence.to_numpy(dtype=float)
    n_t, n_i = values.shape
    surprise = np.zeros((n_t, n_i), dtype=float)
    province_codes = _encode_provinces(presence.columns, province_of)

    gate = (
        np.ones(n_t, dtype=bool)
        if active_days is None
        else _as_day_gate(active_days, presence.index)
    )

    president = None
    if mask_presidents and is_president is not None:
        president = is_president.to_numpy(dtype=bool)

    # Effective observations: chair-days become non-informative when masking.
    effective = values.copy()
    if president is not None:
        effective = np.where(president, np.nan, effective)

    alpha0 = np.zeros(n_i, dtype=float)
    beta0 = np.zeros(n_i, dtype=float)
    alpha = np.zeros(n_i, dtype=float)
    beta = np.zeros(n_i, dtype=float)
    started = np.zeros(n_i, dtype=bool)

    # Gated history indices for window mode (subject-time, not raw calendar).
    gated_times: list[int] = []

    for t in range(n_t):
        if not gate[t]:
            continue

        row = effective[t]
        active = np.isfinite(row)
        new = active & ~started

        if np.any(new):
            for j in np.flatnonzero(new):
                if baseline == "laplace":
                    a0, b0 = _baseline_params(0.5, baseline_strength, laplace=True)
                elif baseline == "province":
                    rate = _province_rate_before(
                        effective, t, int(j), province_codes, gate=gate
                    )
                    a0, b0 = _baseline_params(rate, baseline_strength, laplace=False)
                else:
                    rate = _assembly_rate_before(effective, t, int(j), gate=gate)
                    a0, b0 = _baseline_params(rate, baseline_strength, laplace=False)
                alpha0[j] = a0
                beta0[j] = b0
                alpha[j] = a0
                beta[j] = b0
                started[j] = True

        updating = started & active
        if not np.any(updating):
            gated_times.append(t)
            continue

        if memory == "window":
            # Last `window` gated days strictly before t.
            prior_gated = [g for g in gated_times if g < t][-window:]
            if not prior_gated:
                a_prior = alpha0.copy()
                b_prior = beta0.copy()
            else:
                hist = effective[prior_gated, :]
                valid = np.isfinite(hist)
                count = valid.sum(axis=0).astype(float)
                sum_a = np.nansum(hist, axis=0)
                a_prior = alpha0 + sum_a
                b_prior = beta0 + (count - sum_a)
            a_prior = np.maximum(a_prior, EPS)
            b_prior = np.maximum(b_prior, EPS)
        else:
            a_prior = np.maximum(alpha, EPS)
            b_prior = np.maximum(beta, EPS)

        a_obs = np.where(updating, row, 0.0)
        a_obs = np.clip(a_obs, 0.0, 1.0)
        a_post = a_prior + a_obs
        b_post = b_prior + (1.0 - a_obs)

        kl = beta_kl(a_post, b_post, a_prior, b_prior)
        surprise[t, updating] = np.asarray(kl)[updating]

        if memory == "decay":
            alpha = np.where(updating, gamma * a_post, alpha)
            beta = np.where(updating, gamma * b_post, beta)
            alpha = np.maximum(alpha, EPS)
            beta = np.maximum(beta, EPS)

        if president is not None:
            surprise[t, president[t]] = 0.0

        gated_times.append(t)

    return pd.DataFrame(surprise, index=presence.index, columns=presence.columns)


def compute_bayesian_rpp_subject(
    presence: pd.DataFrame,
    subject_days: pd.Series | pd.Index | np.ndarray | list,
    **kwargs,
) -> pd.DataFrame:
    """Subject-conditioned surprise S_i,t^(x): Beta-KL updates only on t in T_x.

    Non-subject calendar days freeze the subject-layer belief (no habituation from
    unrelated sittings). See docs/RPP_BAYESIAN_FRAMEWORK.md §6b / Step 5.
    """
    return compute_bayesian_rpp(presence, active_days=subject_days, **kwargs)


def naive_residual(presence: pd.DataFrame) -> pd.DataFrame:
    """Row-mean deviation A − E (comparison baseline only)."""
    presence = _ensure_period_index(presence)
    filled = presence.astype(float)
    expected = filled.mean(axis=1)
    return filled.subtract(expected, axis=0)


def _synthetic_presence(n_days: int = 60) -> pd.DataFrame:
    """Routine attendee vs rare 'Vloot' spike for demos/tests."""
    idx = pd.period_range("1626-01-01", periods=n_days, freq="D")
    routine = np.ones(n_days, dtype=float)
    rare = np.zeros(n_days, dtype=float)
    spike_i = min(40, n_days - 1)
    rare[spike_i] = 1.0  # single presence on a Vloot-dossier day
    background = np.random.default_rng(0).binomial(1, 0.4, size=(n_days, 3)).astype(float)
    data = np.column_stack([routine, rare, background])
    return pd.DataFrame(
        data,
        index=idx,
        columns=["routine", "rare_vloot", "bg0", "bg1", "bg2"],
    )


def compare_naive_window_decay(
    presence: pd.DataFrame,
    *,
    window: int = 365,
    gamma: float = 0.99,
    **bayes_kwargs,
) -> dict[str, pd.DataFrame]:
    """Return naive A−E plus Bayesian S under both memory modes (for side-by-side compare)."""
    return {
        "naive": naive_residual(presence),
        "bayes_window": compute_bayesian_rpp(
            presence, memory="window", window=window, **bayes_kwargs
        ),
        "bayes_decay": compute_bayesian_rpp(
            presence, memory="decay", gamma=gamma, **bayes_kwargs
        ),
    }


def run_spike_demo() -> pd.DataFrame:
    """Print Intermediate Result: naive vs window vs decay on a Vloot spike day."""
    presence = _synthetic_presence()
    comps = compare_naive_window_decay(presence, window=30, gamma=0.99)
    spike_day = presence.index[min(40, len(presence) - 1)]
    cols = ["routine", "rare_vloot"]
    summary = pd.DataFrame(
        {
            "A": presence.loc[spike_day, cols],
            "naive_A_minus_E": comps["naive"].loc[spike_day, cols],
            "S_window": comps["bayes_window"].loc[spike_day, cols],
            "S_decay_default": comps["bayes_decay"].loc[spike_day, cols],
        }
    )
    print("Synthetic surprise-spike demo (rare_vloot = single Vloot presence)")
    print("Library default memory: exponential decay (gamma=0.99); window kept for compare.")
    print(summary.to_string(float_format=lambda x: f"{x:0.6f}"))
    print()
    rare_d = float(summary.loc["rare_vloot", "S_decay_default"])
    rare_w = float(summary.loc["rare_vloot", "S_window"])
    rout_d = float(summary.loc["routine", "S_decay_default"])
    rout_w = float(summary.loc["routine", "S_window"])
    print(
        f"Peak contrast decay:  rare={rare_d:.6f} vs routine={rout_d:.6f} "
        f"(ratio {rare_d / max(rout_d, 1e-12):.1f}x)"
    )
    print(
        f"Peak contrast window: rare={rare_w:.6f} vs routine={rout_w:.6f} "
        f"(ratio {rare_w / max(rout_w, 1e-12):.1f}x)"
    )
    print(
        "Naive A−E on spike day is identical for routine and rare "
        f"({float(summary.loc['routine', 'naive_A_minus_E']):.3f}) — no discrimination."
    )
    return summary


def _synthetic_subject_contrast(n_days: int = 80) -> tuple[pd.DataFrame, pd.Series]:
    """Habitual attendance week vs Vloot subject-week for the same non-specialist.

    Returns presence and boolean subject gate (Vloot days).
    """
    idx = pd.period_range("1626-06-01", periods=n_days, freq="D")
    rng = np.random.default_rng(3)
    bg = rng.binomial(1, 0.4, size=(n_days, 4)).astype(float)
    # focus: mostly absent; present for a habitual week (no subject) and a Vloot week
    focus = np.zeros(n_days, dtype=float)
    focus[20:27] = 1.0   # habitual week (not on subject calendar)
    focus[50:57] = 1.0   # Vloot week (on subject calendar)
    presence = pd.DataFrame(
        np.column_stack([focus, bg]),
        index=idx,
        columns=["focus", "b0", "b1", "b2", "b3"],
    )
    subject = pd.Series(False, index=idx)
    subject.iloc[50:57] = True
    return presence, subject


def run_subject_demo() -> pd.DataFrame:
    """Show global dampening vs subject-layer retention on a Vloot week."""
    presence, subject = _synthetic_subject_contrast()
    s_global = compute_bayesian_rpp(presence)
    s_subj = compute_bayesian_rpp_subject(presence, subject)
    rows = {
        "habit_week_first": presence.index[20],
        "vloot_week_first": presence.index[50],
    }
    summary = pd.DataFrame(
        {
            "A_focus": [presence.loc[i, "focus"] for i in rows.values()],
            "S_global": [s_global.loc[i, "focus"] for i in rows.values()],
            "S_vloot": [s_subj.loc[i, "focus"] for i in rows.values()],
        },
        index=list(rows),
    )
    print("Subject-conditioned demo: first day of habitual week vs Vloot week")
    print(summary.to_string(float_format=lambda x: f"{x:0.6f}"))
    print()
    print(
        "After the habit week, global S on the first Vloot day is already low; "
        "S^(vloot) stays high because non-subject sittings do not update that layer."
    )
    return summary


if __name__ == "__main__":
    run_spike_demo()
    print()
    run_subject_demo()
