"""End-to-end scoring pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from core.config import settings
from core.features import build_features, FEATURE_COLUMNS_FOR_MODEL
from core.fingerprint import flag_exact_duplicates, flag_near_duplicates_by_jitter, LSHFingerprinter
from core.detectors.rules import evaluate_rules
from core.detectors.isolation import IsolationDetector
from core.detectors.autoencoder import AutoencoderDetector
from core.ensemble import apply_decision
from core.explain import build_reason_tags
from core.errors import ModelNotReadyError


@dataclass
class ScoreArtifacts:
    isolation: IsolationDetector
    autoencoder: AutoencoderDetector
    reference_df: pd.DataFrame


def model_paths(models_dir: Optional[Path] = None) -> dict[str, Path]:
    d = models_dir or settings.models_dir
    return {
        "isolation": d / "isolation_forest.joblib",
        "autoencoder": d / "autoencoder.joblib",
        "reference": d / "reference_clean.csv",
    }


def save_artifacts(art: ScoreArtifacts, models_dir: Optional[Path] = None) -> None:
    paths = model_paths(models_dir)
    paths["isolation"].parent.mkdir(parents=True, exist_ok=True)
    art.isolation.save(str(paths["isolation"]))
    art.autoencoder.save(str(paths["autoencoder"]))
    art.reference_df.to_csv(paths["reference"], index=False)


def load_artifacts(models_dir: Optional[Path] = None) -> ScoreArtifacts:
    paths = model_paths(models_dir)
    missing = [name for name, p in paths.items() if not p.exists()]
    if missing:
        raise ModelNotReadyError(
            "Baseline model artifacts are missing: " + ", ".join(missing) +
            ". Train the baseline first (scripts/train_baseline.py) or use the demo button."
        )
    iso = IsolationDetector.load(str(paths["isolation"]))
    ae = AutoencoderDetector.load(str(paths["autoencoder"]))
    ref = pd.read_csv(paths["reference"])
    return ScoreArtifacts(isolation=iso, autoencoder=ae, reference_df=ref)


def fit_baseline(clean_df: pd.DataFrame, feature_cols: list[str] | None = None) -> ScoreArtifacts:
    feature_cols = feature_cols or FEATURE_COLUMNS_FOR_MODEL
    feats = build_features(clean_df)
    # keep only rows with enough signal
    available = [c for c in feature_cols if c in feats.columns]
    if not available:
        raise ValueError("No feature columns available for training")
    iso = IsolationDetector().fit(feats, available)
    ae = AutoencoderDetector().fit(feats, available)
    # store a small reference sample for rule percentiles
    ref = feats.sample(n=min(len(feats), 5000), random_state=settings.seed) if len(feats) > 5000 else feats.copy()
    return ScoreArtifacts(isolation=iso, autoencoder=ae, reference_df=ref)


def score_dataset(df: pd.DataFrame, artifacts: ScoreArtifacts, tau: float | None = None) -> pd.DataFrame:
    """Score a normalized canonical dataframe and return scored rows."""
    tau = settings.tau if tau is None else tau
    work = build_features(df)

    # Duplicates
    work = flag_exact_duplicates(work)
    lsh = LSHFingerprinter()
    # Fit LSH on reference for stable buckets; fall back to current if needed
    ref = build_features(artifacts.reference_df)
    try:
        ref_cols = [c for c in artifacts.isolation.feature_cols if c in ref.columns] or [c for c in FEATURE_COLUMNS_FOR_MODEL if c in ref.columns]
        work_cols = [c for c in artifacts.isolation.feature_cols if c in work.columns] or [c for c in FEATURE_COLUMNS_FOR_MODEL if c in work.columns]
        lsh.fit(ref, ref_cols)
        work = lsh.flag_near_duplicates(work, work_cols)
    except Exception:
        # if LSH fails, continue without near-dup signal
        work["is_near_duplicate"] = False
        work["lsh_bucket"] = ""

    # Jitter-based near-dup pass (catches ±2% style copies reliably)
    try:
        work = flag_near_duplicates_by_jitter(work)
    except Exception:
        if "is_near_duplicate" not in work.columns:
            work["is_near_duplicate"] = False

    # Rules
    rules = evaluate_rules(work, reference=ref)
    work["s_rule"] = rules["s_rule"]
    work["rule_tags"] = rules["rule_tags"]
    work["hard_rule_fired"] = rules["hard_rule_fired"]

    # ML scores
    feat_cols = artifacts.isolation.feature_cols or FEATURE_COLUMNS_FOR_MODEL
    work["s_if"] = artifacts.isolation.score(work)
    work["s_ae"] = artifacts.autoencoder.score(work)

    # Explanations (per-feature AE error)
    try:
        per_feat = artifacts.autoencoder.per_feature_error(work)
    except Exception:
        per_feat = None
    work["tags"] = build_reason_tags(work, per_feature_error=per_feat)
    # also attach top AE features for UI
    if per_feat is not None:
        top = per_feat.abs()
        top_cols = []
        for i in range(len(top)):
            row = top.iloc[i].sort_values(ascending=False).head(3)
            top_cols.append({k: float(v) for k, v in row.items()})
        work["ae_top_features"] = top_cols
    else:
        work["ae_top_features"] = [{} for _ in range(len(work))]

    # Ensemble + decision
    scored = apply_decision(work, tau=tau)

    # Ensure tags is a plain list
    scored["tags"] = scored["tags"].apply(lambda x: list(x) if isinstance(x, (list, tuple)) else ([] if pd.isna(x) else [str(x)]))
    return scored
