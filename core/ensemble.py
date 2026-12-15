"""Ensemble scoring."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import settings


def compute_risk(s_if: np.ndarray, s_ae: np.ndarray, s_rule: np.ndarray,
                 w_if: float | None = None, w_ae: float | None = None, w_rule: float | None = None) -> np.ndarray:
    w_if = settings.weight_if if w_if is None else w_if
    w_ae = settings.weight_ae if w_ae is None else w_ae
    w_rule = settings.weight_rule if w_rule is None else w_rule
    total = w_if + w_ae + w_rule
    if abs(total - 1.0) > 1e-6:
        # normalize defensively
        w_if, w_ae, w_rule = w_if / total, w_ae / total, w_rule / total
    r = w_if * np.clip(s_if, 0, 1) + w_ae * np.clip(s_ae, 0, 1) + w_rule * np.clip(s_rule, 0, 1)
    return np.clip(r, 0.0, 1.0)


def apply_decision(df: pd.DataFrame, tau: float | None = None) -> pd.DataFrame:
    out = df.copy()
    tau = settings.tau if tau is None else tau
    out["risk"] = compute_risk(out["s_if"].to_numpy(), out["s_ae"].to_numpy(), out["s_rule"].to_numpy())
    hard = out.get("hard_rule_fired", False)
    if not isinstance(hard, pd.Series):
        hard = pd.Series([bool(hard)] * len(out), index=out.index)
    out["flagged"] = (out["risk"] >= float(tau)) | hard.fillna(False).astype(bool)
    out["decision"] = np.where(out["flagged"], "Quarantine", "Clean")
    out["tau"] = float(tau)
    return out
