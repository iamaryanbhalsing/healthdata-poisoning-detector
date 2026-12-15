"""Feature extraction for the poisoning detector."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with derived features used by detectors.

    Keeps original columns and adds derived ones. Missing values remain NaN.
    """
    out = df.copy()

    # Time deltas in hours
    def _to_dt(col):
        if col not in out.columns:
            return pd.Series(pd.NaT, index=out.index)
        return pd.to_datetime(out[col], errors="coerce")

    admit = _to_dt("admit_ts")
    diag = _to_dt("diag_ts")
    med = _to_dt("med_ts")
    discharge = _to_dt("discharge_ts")

    out["los_hours"] = (discharge - admit).dt.total_seconds() / 3600.0
    out["admit_to_diag_h"] = (diag - admit).dt.total_seconds() / 3600.0
    out["diag_to_med_h"] = (med - diag).dt.total_seconds() / 3600.0
    out["admit_to_med_h"] = (med - admit).dt.total_seconds() / 3600.0
    out["med_to_discharge_h"] = (discharge - med).dt.total_seconds() / 3600.0

    # Ratios / clinical combos
    age = pd.to_numeric(out.get("age"), errors="coerce")
    hr = pd.to_numeric(out.get("hr"), errors="coerce")
    sbp = pd.to_numeric(out.get("sbp"), errors="coerce")
    dbp = pd.to_numeric(out.get("dbp"), errors="coerce")
    temp = pd.to_numeric(out.get("temp_c"), errors="coerce")

    out["bp_age_ratio"] = np.where(age > 0, sbp / age, np.nan)
    out["hr_temp_ratio"] = np.where(temp > 0, hr / temp, np.nan)
    out["shock_index"] = np.where(sbp > 0, hr / sbp, np.nan)
    out["pulse_pressure"] = sbp - dbp
    out["map_proxy"] = dbp + (sbp - dbp) / 3.0

    # Missingness indicators (useful for explanations, not for hard flagging)
    for col in ["age", "hr", "sbp", "dbp", "temp_c", "spo2", "rr", "admit_ts", "discharge_ts"]:
        if col in out.columns:
            out[f"missing_{col}"] = out[col].isna().astype(int)

    return out


FEATURE_COLUMNS_FOR_MODEL = [
    "age", "hr", "sbp", "dbp", "temp_c", "spo2", "rr",
    "bp_age_ratio", "hr_temp_ratio", "shock_index", "pulse_pressure", "map_proxy",
    "los_hours", "admit_to_diag_h", "diag_to_med_h",
]
