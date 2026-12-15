import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from core.ingestion import DatasetIngestor
from core.schema import SchemaMap


def test_tc01_ingest_valid_csv(tmp_path):
    df = pd.DataFrame({
        "record_id": ["r1", "r2"],
        "patient_id": ["p1", "p2"],
        "age": [30, 40],
        "hr": [80, 90],
        "sbp": [120, 130],
        "dbp": [80, 85],
        "temp_c": [36.7, 37.0],
        "spo2": [98, 97],
        "rr": [16, 18],
        "admit_ts": ["2025-01-01 08:00:00", "2025-01-02 09:00:00"],
        "discharge_ts": ["2025-01-01 12:00:00", "2025-01-02 13:00:00"],
    })
    path = tmp_path / "valid.csv"
    df.to_csv(path, index=False)

    ing = DatasetIngestor()
    smap = SchemaMap(**{c: c for c in df.columns})
    out, report = ing.ingest(str(path), smap, filename="valid.csv")

    assert len(out) == 2
    assert report.rows == 2
    assert out["record_id"].notna().all()
    assert pd.api.types.is_numeric_dtype(out["hr"])


def test_tc01_ingest_accepts_in_memory_dataframe():
    """Schema Map passes session-state DataFrames, not file paths."""
    df = pd.DataFrame({"record_id": ["r1"], "patient_id": ["p1"], "hr": [80]})
    smap = SchemaMap(record_id="record_id", patient_id="patient_id", hr="hr")
    out, report = DatasetIngestor().ingest(df, smap)

    assert report.rows == 1
    assert out["record_id"].iloc[0] == "r1"
    assert out["hr"].iloc[0] == 80.0
