"""SQLAlchemy table definitions."""
from __future__ import annotations

from datetime import datetime, timezone
from sqlalchemy import String, Integer, Float, DateTime, Text, JSON
from sqlalchemy.orm import Mapped, mapped_column

from data_layer.db import Base


class Batch(Base):
    __tablename__ = "batches"

    batch_id: Mapped[str] = mapped_column(String, primary_key=True)
    filename: Mapped[str] = mapped_column(String, default="")
    rows: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    tau: Mapped[float] = mapped_column(Float, default=0.6)
    weights_json: Mapped[dict] = mapped_column(JSON, default=dict)
    model_version: Mapped[str] = mapped_column(String, default="v0")


class StagingRecord(Base):
    __tablename__ = "staging"

    record_id: Mapped[str] = mapped_column(String, primary_key=True)
    batch_id: Mapped[str] = mapped_column(String, index=True)
    patient_id: Mapped[str | None] = mapped_column(String, nullable=True)
    age: Mapped[float | None] = mapped_column(Float, nullable=True)
    sex: Mapped[str | None] = mapped_column(String, nullable=True)
    hr: Mapped[float | None] = mapped_column(Float, nullable=True)
    sbp: Mapped[float | None] = mapped_column(Float, nullable=True)
    dbp: Mapped[float | None] = mapped_column(Float, nullable=True)
    temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    spo2: Mapped[float | None] = mapped_column(Float, nullable=True)
    rr: Mapped[float | None] = mapped_column(Float, nullable=True)
    admit_ts: Mapped[str | None] = mapped_column(String, nullable=True)
    diag_ts: Mapped[str | None] = mapped_column(String, nullable=True)
    med_ts: Mapped[str | None] = mapped_column(String, nullable=True)
    discharge_ts: Mapped[str | None] = mapped_column(String, nullable=True)
    diagnosis_code: Mapped[str | None] = mapped_column(String, nullable=True)
    site_id: Mapped[str | None] = mapped_column(String, nullable=True)
    derived_json: Mapped[dict] = mapped_column(JSON, default=dict)


class Score(Base):
    __tablename__ = "scores"

    record_id: Mapped[str] = mapped_column(String, primary_key=True)
    batch_id: Mapped[str] = mapped_column(String, index=True)
    s_if: Mapped[float] = mapped_column(Float, default=0.0)
    s_ae: Mapped[float] = mapped_column(Float, default=0.0)
    s_rule: Mapped[float] = mapped_column(Float, default=0.0)
    risk: Mapped[float] = mapped_column(Float, default=0.0)
    flagged: Mapped[int] = mapped_column(Integer, default=0)  # 0/1
    tags_json: Mapped[list] = mapped_column(JSON, default=list)


class CleanRecord(Base):
    __tablename__ = "clean_store"

    record_id: Mapped[str] = mapped_column(String, primary_key=True)
    batch_id: Mapped[str] = mapped_column(String, index=True)
    patient_id: Mapped[str | None] = mapped_column(String, nullable=True)
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict)
    source: Mapped[str] = mapped_column(String, default="auto")  # auto|override


class QuarantineRecord(Base):
    __tablename__ = "quarantine"

    record_id: Mapped[str] = mapped_column(String, primary_key=True)
    batch_id: Mapped[str] = mapped_column(String, index=True)
    risk: Mapped[float] = mapped_column(Float, default=0.0)
    tags_json: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String, default="pending")  # pending|overridden|confirmed
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict)


class AuditLog(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    actor_role: Mapped[str] = mapped_column(String, default="system")
    action: Mapped[str] = mapped_column(String)
    batch_id: Mapped[str | None] = mapped_column(String, nullable=True)
    record_id: Mapped[str | None] = mapped_column(String, nullable=True)
    detail_json: Mapped[dict] = mapped_column(JSON, default=dict)
