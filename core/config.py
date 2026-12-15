"""Application configuration.

All tunable values live here. Weights must sum to 1.
"""
from __future__ import annotations

from pathlib import Path
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Paths
    root_dir: Path = ROOT
    data_dir: Path = ROOT / "data"
    runtime_dir: Path = ROOT / "data" / "runtime"
    sample_dir: Path = ROOT / "data" / "sample"
    models_dir: Path = ROOT / "models"
    db_url: str = "sqlite:///" + str(ROOT / "data" / "runtime" / "app.db")

    # Reproducibility
    seed: int = 42

    # Scoring
    tau: float = Field(default=0.60, ge=0.0, le=1.0)
    weight_if: float = Field(default=0.35, ge=0.0, le=1.0)
    weight_ae: float = Field(default=0.40, ge=0.0, le=1.0)
    weight_rule: float = Field(default=0.25, ge=0.0, le=1.0)
    cost_fn: float = Field(default=5.0, gt=0)
    cost_fp: float = Field(default=1.0, gt=0)

    # Upload
    max_upload_mb: int = 200

    # Autoencoder
    ae_hidden_1: int = 16
    ae_hidden_2: int = 8
    ae_epochs: int = 60
    ae_batch_size: int = 256
    ae_lr: float = 1e-3
    ae_patience: int = 7

    # Isolation Forest
    if_n_estimators: int = 200
    if_contamination: float = 0.05

    # Fingerprinting
    lsh_num_planes: int = 16
    lsh_distance_eps: float = 1.00  # on standardized numeric space (prototype; clean min-NN observed >1.1)

    # Clinical plausibility ranges (configurable; review with guide)
    hr_min: float = 10
    hr_max: float = 300
    sbp_min: float = 30
    sbp_max: float = 300
    dbp_min: float = 10
    dbp_max: float = 200
    temp_c_min: float = 25
    temp_c_max: float = 45
    spo2_min: float = 30
    spo2_max: float = 100
    rr_min: float = 4
    rr_max: float = 80
    age_min: float = 0
    age_max: float = 120

    @model_validator(mode="after")
    def validate_weights(self) -> "Settings":
        total = self.weight_if + self.weight_ae + self.weight_rule
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total:.6f}")
        return self

    def ensure_dirs(self) -> None:
        for p in [self.runtime_dir, self.sample_dir, self.models_dir]:
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
