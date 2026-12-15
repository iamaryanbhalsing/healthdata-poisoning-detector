"""Deterministic clinical plausibility rules.

Returns per-row rule score (0-1) and reason tags.
Hard rules => score 1.0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import settings


HARD_TAGS = {
    "T1": "Impossible treatment timeline: discharge before admission",
    "T2": "Impossible treatment timeline: event before admission",
    "T3": "Medication after discharge",
    "V1": "Out-of-range physiological value: HR",
    "V2": "Out-of-range physiological value: BP",
    "V3": "Impossible BP: systolic <= diastolic",
    "V4": "Out-of-range physiological value: Temp",
    "V5": "Out-of-range physiological value: SpO2",
    "V6": "Out-of-range physiological value: Age",
    "V7": "Out-of-range physiological value: RR",
    "D1": "Exact duplicate record",
}


def evaluate_rules(df: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Evaluate rules on a dataframe.

    Expects canonical columns and optionally derived columns.
    Returns columns: s_rule, rule_tags, hard_rule_fired.
    """
    n = len(df)
    s_rule = np.zeros(n, dtype=float)
    hard = np.zeros(n, dtype=bool)
    tags: list[list[str]] = [[] for _ in range(n)]

    def fire(mask: pd.Series | np.ndarray, rule_id: str, score: float, is_hard: bool = False):
        m = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        idxs = np.where(m.to_numpy())[0]
        for i in idxs:
            tags[i].append(HARD_TAGS.get(rule_id, rule_id))
            s_rule[i] = max(s_rule[i], score)
            if is_hard:
                hard[i] = True

    # timestamps
    def _ts(col):
        if col not in df.columns:
            return pd.Series(pd.NaT, index=df.index)
        return pd.to_datetime(df[col], errors="coerce")

    admit = _ts("admit_ts")
    diag = _ts("diag_ts")
    med = _ts("med_ts")
    discharge = _ts("discharge_ts")

    fire(discharge.notna() & admit.notna() & (discharge < admit), "T1", 1.0, True)
    fire(diag.notna() & admit.notna() & (diag < admit), "T2", 1.0, True)
    fire(med.notna() & admit.notna() & (med < admit), "T2", 1.0, True)
    fire(med.notna() & discharge.notna() & (med > discharge), "T3", 1.0, True)

    # vitals
    hr = pd.to_numeric(df.get("hr"), errors="coerce")
    sbp = pd.to_numeric(df.get("sbp"), errors="coerce")
    dbp = pd.to_numeric(df.get("dbp"), errors="coerce")
    temp = pd.to_numeric(df.get("temp_c"), errors="coerce")
    spo2 = pd.to_numeric(df.get("spo2"), errors="coerce")
    age = pd.to_numeric(df.get("age"), errors="coerce")
    rr = pd.to_numeric(df.get("rr"), errors="coerce")

    fire(hr.notna() & ((hr < settings.hr_min) | (hr > settings.hr_max)), "V1", 1.0, True)
    fire((sbp.notna() & ((sbp < settings.sbp_min) | (sbp > settings.sbp_max))) |
         (dbp.notna() & ((dbp < settings.dbp_min) | (dbp > settings.dbp_max))), "V2", 1.0, True)
    fire(sbp.notna() & dbp.notna() & (sbp <= dbp), "V3", 1.0, True)
    fire(temp.notna() & ((temp < settings.temp_c_min) | (temp > settings.temp_c_max)), "V4", 1.0, True)
    fire(spo2.notna() & ((spo2 < settings.spo2_min) | (spo2 > settings.spo2_max)), "V5", 1.0, True)
    fire(age.notna() & ((age < settings.age_min) | (age > settings.age_max)), "V6", 1.0, True)
    fire(rr.notna() & ((rr < settings.rr_min) | (rr > settings.rr_max)), "V7", 1.0, True)

    # D1 exact duplicate
    if "is_exact_duplicate" in df.columns:
        fire(df["is_exact_duplicate"].fillna(False), "D1", 1.0, True)

    # Soft rules
    # S1: extreme but within plausible range - use reference percentiles when available
    ref = reference if reference is not None else df
    def soft_extreme(col: str, series: pd.Series):
        r = pd.to_numeric(ref.get(col), errors="coerce")
        s = pd.to_numeric(series, errors="coerce")
        if r.notna().sum() < 20:
            return pd.Series(False, index=df.index)
        lo, hi = r.quantile(0.01), r.quantile(0.99)
        return s.notna() & ((s < lo) | (s > hi))

    for col, series in [("hr", hr), ("sbp", sbp), ("dbp", dbp), ("temp_c", temp), ("spo2", spo2), ("rr", rr)]:
        # only soft-fire when not already a hard out-of-range for that same value
        m = soft_extreme(col, series)
        # exclude hard-range violations
        m = m & ~hard  # don't add soft noise on hard rows (still ok to add, but keep simple)
        idxs = np.where(m.to_numpy())[0]
        for i in idxs:
            tag = f"Extreme value for {col.upper() if col != 'temp_c' else 'Temp'} (outside reference 1st/99th percentile)"
            if tag not in tags[i]:
                tags[i].append(tag)
                s_rule[i] = max(s_rule[i], 0.4)

    # S2: shock index high
    shock = pd.to_numeric(df.get("shock_index"), errors="coerce")
    los = pd.to_numeric(df.get("los_hours"), errors="coerce")
    s2 = shock.notna() & (shock > 1.3) & (los.notna()) & (los < 6)
    idxs = np.where(s2.fillna(False).to_numpy())[0]
    for i in idxs:
        tag = "High shock index with very short length of stay"
        if tag not in tags[i]:
            tags[i].append(tag)
            s_rule[i] = max(s_rule[i], 0.6)

    # S3/D2: near duplicate (verified by LSH+distance)
    if "is_near_duplicate" in df.columns:
        m = df["is_near_duplicate"].fillna(False)
        idxs = np.where(m.to_numpy())[0]
        for i in idxs:
            tag = "Near-duplicate record (similar trajectory)"
            if tag not in tags[i]:
                tags[i].append(tag)
                s_rule[i] = max(s_rule[i], 1.0)
                hard[i] = True

    # S4: implausible gaps
    for col, label in [("admit_to_diag_h", "admission-to-diagnosis"), ("diag_to_med_h", "diagnosis-to-medication"), ("los_hours", "length of stay")]:
        series = pd.to_numeric(df.get(col), errors="coerce")
        r = pd.to_numeric(ref.get(col), errors="coerce") if ref is not None else series
        if r.notna().sum() < 20:
            continue
        lo, hi = r.quantile(0.005), r.quantile(0.995)
        m = series.notna() & ((series < lo) | (series > hi))
        # ignore negative LOS/admit-diag here? negatives are already hard timeline rules
        if col in ("admit_to_diag_h", "los_hours", "diag_to_med_h"):
            m = m & (series >= 0)
        idxs = np.where(m.fillna(False).to_numpy())[0]
        for i in idxs:
            tag = f"Implausible {label} gap"
            if tag not in tags[i]:
                tags[i].append(tag)
                s_rule[i] = max(s_rule[i], 0.5)

    # missing timestamps note (not a flag)
    missing_ts = pd.Series(False, index=df.index)
    for col in ["admit_ts", "discharge_ts"]:
        if col in df.columns:
            missing_ts = missing_ts | pd.to_datetime(df[col], errors="coerce").isna()
    # we don't add score; caller may add tag as info - skip to avoid noise

    result = pd.DataFrame({
        "s_rule": np.clip(s_rule, 0, 1),
        "rule_tags": tags,
        "hard_rule_fired": hard,
    }, index=df.index)
    return result
