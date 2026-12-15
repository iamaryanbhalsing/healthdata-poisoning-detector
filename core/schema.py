"""Canonical schema and mapping models."""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


# Canonical columns the pipeline expects after mapping.
CANONICAL_COLUMNS = [
    "record_id",
    "patient_id",
    "age",
    "sex",
    "hr",
    "sbp",
    "dbp",
    "temp_c",
    "spo2",
    "rr",
    "admit_ts",
    "diag_ts",
    "med_ts",
    "discharge_ts",
    "diagnosis_code",
    "site_id",
]

REQUIRED_FOR_SCAN = ["patient_id"]  # minimal; others can be missing but flagged

NUMERIC_COLUMNS = ["age", "hr", "sbp", "dbp", "temp_c", "spo2", "rr"]
TIMESTAMP_COLUMNS = ["admit_ts", "diag_ts", "med_ts", "discharge_ts"]
CATEGORICAL_COLUMNS = ["sex", "diagnosis_code", "site_id"]


class SchemaMap(BaseModel):
    """Maps source CSV columns to canonical columns."""

    record_id: Optional[str] = None
    patient_id: Optional[str] = None
    age: Optional[str] = None
    sex: Optional[str] = None
    hr: Optional[str] = None
    sbp: Optional[str] = None
    dbp: Optional[str] = None
    temp_c: Optional[str] = None
    spo2: Optional[str] = None
    rr: Optional[str] = None
    admit_ts: Optional[str] = None
    diag_ts: Optional[str] = None
    med_ts: Optional[str] = None
    discharge_ts: Optional[str] = None
    diagnosis_code: Optional[str] = None
    site_id: Optional[str] = None

    # Normalization options
    temp_unit: str = Field(default="C", pattern="^(C|F)$")
    timestamp_dayfirst: bool = False

    def to_rename_dict(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for canon in CANONICAL_COLUMNS:
            src = getattr(self, canon)
            if src:
                out[src] = canon
        return out

    def missing_required(self) -> list[str]:
        missing = []
        for col in REQUIRED_FOR_SCAN:
            if not getattr(self, col):
                missing.append(col)
        return missing
