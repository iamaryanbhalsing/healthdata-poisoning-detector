"""Route scored rows into clean/quarantine buckets."""
from __future__ import annotations

import pandas as pd


def partition(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    flagged = df["flagged"].fillna(False).astype(bool)
    quarantine = df[flagged].copy()
    clean = df[~flagged].copy()
    return clean, quarantine
