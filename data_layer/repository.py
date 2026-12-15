"""Repository helpers for DB reads/writes."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import select, delete

from data_layer.db import session_scope, init_db
from data_layer.models import Batch, StagingRecord, Score, CleanRecord, QuarantineRecord, AuditLog


class Repository:
    def __init__(self) -> None:
        init_db()

    def create_batch(self, batch_id: str, filename: str, rows: int, tau: float, weights: dict, model_version: str = "v0") -> None:
        with session_scope() as s:
            s.add(Batch(batch_id=batch_id, filename=filename, rows=rows, created_at=datetime.now(timezone.utc),
                        tau=tau, weights_json=weights, model_version=model_version))

    def save_staging(self, batch_id: str, df: pd.DataFrame) -> None:
        records = []
        for _, row in df.iterrows():
            rec = row.to_dict()
            derived = {k: rec.pop(k) for k in list(rec.keys()) if k not in {
                "record_id","batch_id","patient_id","age","sex","hr","sbp","dbp","temp_c","spo2","rr",
                "admit_ts","diag_ts","med_ts","discharge_ts","diagnosis_code","site_id"}}
            # stringify timestamps
            for ts_col in ["admit_ts","diag_ts","med_ts","discharge_ts"]:
                v = rec.get(ts_col)
                if pd.isna(v):
                    rec[ts_col] = None
                else:
                    rec[ts_col] = str(v)
            for n in ["age","hr","sbp","dbp","temp_c","spo2","rr"]:
                v = rec.get(n)
                rec[n] = None if pd.isna(v) else float(v)
            rec["batch_id"] = batch_id
            rec["derived_json"] = _json_safe(derived)
            records.append(StagingRecord(**rec))
        with session_scope() as s:
            s.query(StagingRecord).filter(StagingRecord.batch_id == batch_id).delete()
            for r in records:
                s.merge(r)

    def save_scores_and_route(self, batch_id: str, scored_df: pd.DataFrame) -> None:
        with session_scope() as s:
            s.query(Score).filter(Score.batch_id == batch_id).delete()
            s.query(CleanRecord).filter(CleanRecord.batch_id == batch_id).delete()
            s.query(QuarantineRecord).filter(QuarantineRecord.batch_id == batch_id).delete()
            for _, row in scored_df.iterrows():
                rec = row.to_dict()
                record_id = str(rec["record_id"])
                tags = rec.get("tags", [])
                if not isinstance(tags, list):
                    tags = [str(tags)] if tags else []
                score = Score(
                    record_id=record_id,
                    batch_id=batch_id,
                    s_if=float(rec.get("s_if", 0.0)),
                    s_ae=float(rec.get("s_ae", 0.0)),
                    s_rule=float(rec.get("s_rule", 0.0)),
                    risk=float(rec.get("risk", 0.0)),
                    flagged=int(bool(rec.get("flagged", False))),
                    tags_json=tags,
                )
                s.merge(score)
                payload = _json_safe(rec)
                if rec.get("flagged"):
                    s.merge(QuarantineRecord(
                        record_id=record_id, batch_id=batch_id, risk=float(rec.get("risk", 0.0)),
                        tags_json=tags, status="pending", payload_json=payload,
                    ))
                else:
                    s.merge(CleanRecord(
                        record_id=record_id, batch_id=batch_id,
                        patient_id=None if pd.isna(rec.get("patient_id")) else str(rec.get("patient_id")),
                        payload_json=payload, source="auto",
                    ))

    def list_quarantine(self, batch_id: str | None = None) -> list[dict]:
        with session_scope() as s:
            stmt = select(QuarantineRecord)
            if batch_id:
                stmt = stmt.where(QuarantineRecord.batch_id == batch_id)
            rows = s.execute(stmt).scalars().all()
            return [{
                "record_id": r.record_id, "batch_id": r.batch_id, "risk": r.risk,
                "tags": r.tags_json, "status": r.status, "payload": r.payload_json,
            } for r in rows]

    def list_clean(self, batch_id: str | None = None) -> list[dict]:
        with session_scope() as s:
            stmt = select(CleanRecord)
            if batch_id:
                stmt = stmt.where(CleanRecord.batch_id == batch_id)
            rows = s.execute(stmt).scalars().all()
            return [{
                "record_id": r.record_id, "batch_id": r.batch_id,
                "patient_id": r.patient_id, "source": r.source, "payload": r.payload_json,
            } for r in rows]

    def override_to_clean(self, record_id: str, actor_role: str, batch_id: str | None = None) -> bool:
        with session_scope() as s:
            q = s.get(QuarantineRecord, record_id)
            if not q:
                return False
            payload = dict(q.payload_json or {})
            payload["source"] = "override"
            s.merge(CleanRecord(record_id=q.record_id, batch_id=q.batch_id,
                                patient_id=payload.get("patient_id"), payload_json=payload, source="override"))
            q.status = "overridden"
            s.add(AuditLog(ts=datetime.now(timezone.utc), actor_role=actor_role, action="override_to_clean",
                           batch_id=batch_id or q.batch_id, record_id=record_id,
                           detail_json={"previous_status": "pending"}))
            return True

    def log(self, actor_role: str, action: str, batch_id: str | None = None,
            record_id: str | None = None, detail: dict | None = None) -> None:
        with session_scope() as s:
            s.add(AuditLog(ts=datetime.now(timezone.utc), actor_role=actor_role, action=action,
                           batch_id=batch_id, record_id=record_id, detail_json=detail or {}))

    def list_audit(self, limit: int = 500) -> list[dict]:
        with session_scope() as s:
            rows = s.execute(select(AuditLog).order_by(AuditLog.ts.desc()).limit(limit)).scalars().all()
            return [{"id": r.id, "ts": r.ts.isoformat(), "actor_role": r.actor_role, "action": r.action,
                     "batch_id": r.batch_id, "record_id": r.record_id, "detail": r.detail_json} for r in rows]

    def list_scores(self, batch_id: str | None = None) -> list[dict]:
        with session_scope() as s:
            stmt = select(Score)
            if batch_id:
                stmt = stmt.where(Score.batch_id == batch_id)
            rows = s.execute(stmt).scalars().all()
            return [{
                "record_id": r.record_id, "batch_id": r.batch_id, "s_if": r.s_if, "s_ae": r.s_ae,
                "s_rule": r.s_rule, "risk": r.risk, "flagged": bool(r.flagged), "tags": r.tags_json,
            } for r in rows]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value
