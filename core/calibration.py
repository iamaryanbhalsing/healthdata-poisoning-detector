"""Threshold calibration utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.config import settings


def cost_for_tau(y_true_poison: np.ndarray, risk: np.ndarray, tau: float,
                 cost_fn: float | None = None, cost_fp: float | None = None) -> float:
    cost_fn = settings.cost_fn if cost_fn is None else cost_fn
    cost_fp = settings.cost_fp if cost_fp is None else cost_fp
    y_pred = risk >= tau
    fn = np.sum((y_true_poison == 1) & (~y_pred))
    fp = np.sum((y_true_poison == 0) & (y_pred))
    return float(cost_fn * fn + cost_fp * fp)


def find_optimal_tau(y_true_poison: np.ndarray, risk: np.ndarray,
                     cost_fn: float | None = None, cost_fp: float | None = None,
                     grid: int = 200) -> dict:
    taus = np.linspace(0, 1, grid)
    costs = [cost_for_tau(y_true_poison, risk, float(t), cost_fn, cost_fp) for t in taus]
    best_i = int(np.argmin(costs))
    tau = float(taus[best_i])
    y_pred = risk >= tau
    tp = int(np.sum((y_true_poison == 1) & y_pred))
    fn = int(np.sum((y_true_poison == 1) & (~y_pred)))
    fp = int(np.sum((y_true_poison == 0) & y_pred))
    tn = int(np.sum((y_true_poison == 0) & (~y_pred)))
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"tau": tau, "cost": costs[best_i], "recall": recall, "fpr": fpr, "tp": tp, "fp": fp, "tn": tn, "fn": fn}
