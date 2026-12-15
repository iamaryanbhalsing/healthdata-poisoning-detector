import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from core.config import settings
from data_layer.db import get_engine, Base, session_scope
from data_layer.repository import Repository
import data_layer.db as dbmod


def _make_repo(tmp_path):
    # Use an isolated sqlite DB for the test
    db_path = tmp_path / "test.db"
    dbmod.engine = get_engine(f"sqlite:///{db_path}")
    dbmod.SessionLocal.configure(bind=dbmod.engine)
    Base.metadata.create_all(bind=dbmod.engine)
    return Repository()


def test_tc06_override_moves_row_to_clean_and_logs(tmp_path):
    repo = _make_repo(tmp_path)
    batch_id = "b1"
    scored = pd.DataFrame([
        {
            "record_id": "r1", "patient_id": "p1", "age": 40, "hr": 450, "sbp": 120, "dbp": 80,
            "temp_c": 37.0, "spo2": 98, "rr": 16, "s_if": 0.2, "s_ae": 0.2, "s_rule": 1.0,
            "risk": 1.0, "flagged": True, "tags": ["Out-of-range physiological value: HR"], "decision": "Quarantine",
        },
        {
            "record_id": "r2", "patient_id": "p2", "age": 30, "hr": 80, "sbp": 120, "dbp": 80,
            "temp_c": 36.8, "spo2": 98, "rr": 16, "s_if": 0.1, "s_ae": 0.1, "s_rule": 0.0,
            "risk": 0.1, "flagged": False, "tags": [], "decision": "Clean",
        },
    ])
    repo.save_scores_and_route(batch_id, scored)

    ok = repo.override_to_clean("r1", actor_role="Admin", batch_id=batch_id)
    assert ok is True

    clean = repo.list_clean(batch_id=batch_id)
    quarantine = repo.list_quarantine(batch_id=batch_id)
    assert any(r["record_id"] == "r1" for r in clean)
    q1 = next(r for r in quarantine if r["record_id"] == "r1")
    assert q1["status"] == "overridden"

    audit = repo.list_audit()
    assert any(a["action"] == "override_to_clean" and a["record_id"] == "r1" for a in audit)


def test_tc07_export_contains_zero_quarantined_rows(tmp_path):
    repo = _make_repo(tmp_path)
    batch_id = "b2"
    scored = pd.DataFrame([
        {"record_id": "r1", "patient_id": "p1", "s_if": 0.9, "s_ae": 0.9, "s_rule": 1.0, "risk": 0.95, "flagged": True, "tags": ["Impossible treatment timeline: discharge before admission"], "decision": "Quarantine"},
        {"record_id": "r2", "patient_id": "p2", "s_if": 0.1, "s_ae": 0.1, "s_rule": 0.0, "risk": 0.1, "flagged": False, "tags": [], "decision": "Clean"},
    ])
    repo.save_scores_and_route(batch_id, scored)

    clean_rows = repo.list_clean(batch_id=batch_id)
    clean_ids = {r["record_id"] for r in clean_rows}
    quarantined_active = {r["record_id"] for r in repo.list_quarantine(batch_id=batch_id) if r["status"] != "overridden"}

    assert "r1" not in clean_ids
    assert "r2" in clean_ids
    assert clean_ids.isdisjoint(quarantined_active)
