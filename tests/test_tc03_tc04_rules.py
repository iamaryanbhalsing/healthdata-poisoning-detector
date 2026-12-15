import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from core.features import build_features
from core.detectors.rules import evaluate_rules


def test_tc03_inverted_timestamps_flagged():
    df = pd.DataFrame([{
        "record_id": "r1", "patient_id": "p1", "age": 40, "hr": 80, "sbp": 120, "dbp": 80,
        "temp_c": 37.0, "spo2": 98, "rr": 16,
        "admit_ts": "2025-01-05 10:00:00",
        "diag_ts": "2025-01-05 11:00:00",
        "med_ts": "2025-01-05 12:00:00",
        "discharge_ts": "2025-01-04 09:00:00",  # inverted
    }])
    feats = build_features(df)
    res = evaluate_rules(feats)
    assert res.loc[0, "s_rule"] == 1.0
    assert res.loc[0, "hard_rule_fired"] == True
    tags = res.loc[0, "rule_tags"]
    assert any("discharge before admission" in t.lower() for t in tags)


def test_tc04_out_of_range_vitals_flagged():
    df = pd.DataFrame([{
        "record_id": "r2", "patient_id": "p2", "age": 40, "hr": 450, "sbp": 120, "dbp": 80,
        "temp_c": 60.0, "spo2": 98, "rr": 16,
        "admit_ts": "2025-01-01 10:00:00",
        "discharge_ts": "2025-01-02 09:00:00",
    }])
    feats = build_features(df)
    res = evaluate_rules(feats)
    assert res.loc[0, "s_rule"] == 1.0
    assert res.loc[0, "hard_rule_fired"] == True
    tags = " ".join(res.loc[0, "rule_tags"]).lower()
    assert "hr" in tags or "temp" in tags
