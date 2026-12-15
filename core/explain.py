"""Explanation helpers for flagged rows."""
from __future__ import annotations

import numpy as np
import pandas as pd


def top_feature_contributions(per_feature_error: pd.DataFrame, top_k: int = 3) -> list[list[str]]:
    """Return per-row top-k feature names by reconstruction error."""
    out: list[list[str]] = []
    cols = list(per_feature_error.columns)
    vals = per_feature_error.to_numpy()
    for i in range(len(per_feature_error)):
        row = vals[i]
        idx = np.argsort(-np.nan_to_num(row, nan=-1.0))[:top_k]
        out.append([cols[j] for j in idx if np.isfinite(row[j])])
    return out


def build_reason_tags(df: pd.DataFrame, per_feature_error: pd.DataFrame | None = None) -> pd.Series:
    """Combine rule tags and model-based explanation tags."""
    tags_col: list[list[str]] = []
    base_tags = df["rule_tags"] if "rule_tags" in df.columns else [[] for _ in range(len(df))]
    top_feats = None
    if per_feature_error is not None and len(per_feature_error) == len(df):
        top_feats = top_feature_contributions(per_feature_error, top_k=3)

    for i in range(len(df)):
        tags = list(base_tags.iloc[i] if isinstance(base_tags, pd.Series) else base_tags[i])
        # Add model explanation if ML score is high but no hard rule
        s_if = float(df["s_if"].iloc[i]) if "s_if" in df.columns else 0.0
        s_ae = float(df["s_ae"].iloc[i]) if "s_ae" in df.columns else 0.0
        hard = bool(df["hard_rule_fired"].iloc[i]) if "hard_rule_fired" in df.columns else False
        if not hard and (s_if >= 0.6 or s_ae >= 0.6):
            if top_feats is not None and top_feats[i]:
                tags.append("Unusual combination of features: " + ", ".join(top_feats[i]))
            else:
                tags.append("Unusual combination of features")
        # de-dupe while preserving order
        seen = set()
        uniq = []
        for t in tags:
            if t not in seen:
                uniq.append(t)
                seen.add(t)
        tags_col.append(uniq)
    return pd.Series(tags_col, index=df.index, name="tags")
