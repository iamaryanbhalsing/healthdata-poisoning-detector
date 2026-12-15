"""Isolation Forest-like detector wrapper.

Uses scikit-learn IsolationForest when available; falls back to a robust
z-score anomaly detector (numpy-only) so the prototype runs in minimal envs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import joblib

from core.config import settings

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except Exception:
    IsolationForest = None  # type: ignore
    StandardScaler = None  # type: ignore
    SKLEARN_AVAILABLE = False


class IsolationDetector:
    def __init__(self) -> None:
        self.feature_cols: list[str] = []
        self._score_min: float = 0.0
        self._score_max: float = 1.0
        self.fitted = False
        self._medians = None
        self._means = None
        self._stds = None
        # sklearn path
        self.scaler = StandardScaler() if SKLEARN_AVAILABLE else None
        self.model = (
            IsolationForest(
                n_estimators=settings.if_n_estimators,
                contamination=settings.if_contamination,
                random_state=settings.seed,
            )
            if SKLEARN_AVAILABLE
            else None
        )

    def _prepare(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        X = df[self.feature_cols].apply(pd.to_numeric, errors="coerce")
        if fit:
            self._medians = X.median(numeric_only=True).fillna(0.0)
            Xf = X.fillna(self._medians)
            self._means = Xf.mean()
            self._stds = Xf.std().replace(0, 1).fillna(1.0)
        med = self._medians if self._medians is not None else X.median(numeric_only=True).fillna(0.0)
        X = X.fillna(med)
        if SKLEARN_AVAILABLE and self.scaler is not None:
            if fit:
                return self.scaler.fit_transform(X.to_numpy(dtype=float))
            return self.scaler.transform(X.to_numpy(dtype=float))
        # numpy fallback: standardized matrix
        means = self._means.to_numpy(dtype=float)
        stds = self._stds.to_numpy(dtype=float)
        return (X.to_numpy(dtype=float) - means) / stds

    def fit(self, df: pd.DataFrame, feature_cols: list[str]) -> "IsolationDetector":
        self.feature_cols = list(feature_cols)
        Z = self._prepare(df, fit=True)
        if SKLEARN_AVAILABLE and self.model is not None:
            self.model.fit(Z)
            raw = -self.model.score_samples(Z)  # higher = more anomalous
        else:
            # Robust anomaly score: mean absolute z-score + max absolute z-score component
            az = np.abs(Z)
            raw = 0.7 * np.mean(az, axis=1) + 0.3 * np.max(az, axis=1)
        self._score_min = float(np.min(raw))
        self._score_max = float(np.max(raw))
        if abs(self._score_max - self._score_min) < 1e-12:
            self._score_max = self._score_min + 1.0
        self.fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("IsolationDetector not fit")
        Z = self._prepare(df, fit=False)
        if SKLEARN_AVAILABLE and self.model is not None:
            raw = -self.model.score_samples(Z)
        else:
            az = np.abs(Z)
            raw = 0.7 * np.mean(az, axis=1) + 0.3 * np.max(az, axis=1)
        s = (raw - self._score_min) / (self._score_max - self._score_min)
        return np.clip(s, 0.0, 1.0)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "IsolationDetector":
        return joblib.load(path)
