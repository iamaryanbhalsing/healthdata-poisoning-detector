from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd

from app.auth import require_login
from app.state import init_state
from app.components.ui import inject_css, disclaimer
from core.schema import CANONICAL_COLUMNS, SchemaMap
from core.ingestion import DatasetIngestor
from core.errors import SchemaError, IngestError

st.set_page_config(page_title="Schema Map - HDPD", page_icon="🛡️", layout="wide")
require_login()
init_state()
inject_css()
st.markdown("# 2. Schema Map")
disclaimer()

raw = st.session_state.get("raw_df")
if raw is None:
    st.warning("No file loaded. Go to **1. Upload** first.")
    st.stop()

cols = ["(none)"] + [str(c) for c in raw.columns]
st.write("Map your source columns to the canonical schema. Unmapped fields remain empty and are handled safely.")

# Heuristic defaults
def guess(name: str) -> str:
    name_l = name.lower()
    for c in raw.columns:
        cl = str(c).lower().strip()
        if cl == name_l or cl.replace(" ", "_") == name_l:
            return str(c)
    aliases = {
        "record_id": ["id", "record", "row_id"],
        "patient_id": ["patient", "subject_id", "patientid", "pid"],
        "age": ["age", "patient_age"],
        "sex": ["sex", "gender"],
        "hr": ["hr", "heart_rate", "heartrate", "pulse"],
        "sbp": ["sbp", "systolic", "systolic_bp"],
        "dbp": ["dbp", "diastolic", "diastolic_bp"],
        "temp_c": ["temp", "temperature", "temp_c", "tempc"],
        "spo2": ["spo2", "oxygen", "o2", "sao2"],
        "rr": ["rr", "resp_rate", "respiratory_rate"],
        "admit_ts": ["admit", "admission", "admit_time", "admit_ts", "admission_time"],
        "diag_ts": ["diag", "diagnosis_time", "diag_ts"],
        "med_ts": ["med", "med_time", "med_ts", "medication_time"],
        "discharge_ts": ["discharge", "discharge_time", "discharge_ts"],
        "diagnosis_code": ["diagnosis", "diagnosis_code", "icd", "icd_code"],
        "site_id": ["site", "site_id", "hospital", "facility"],
    }
    for alias in aliases.get(name, []):
        for c in raw.columns:
            if alias in str(c).lower():
                return str(c)
    return "(none)"

with st.form("schema_map_form"):
    st.markdown("### Column mapping")
    left, right = st.columns(2)
    values = {}
    for i, canon in enumerate(CANONICAL_COLUMNS):
        container = left if i % 2 == 0 else right
        default = guess(canon)
        idx = cols.index(default) if default in cols else 0
        values[canon] = container.selectbox(f"{canon}", cols, index=idx, key=f"map_{canon}")

    st.markdown("### Normalization")
    c1, c2 = st.columns(2)
    temp_unit = c1.selectbox("Temperature unit in source", ["C", "F"], index=0)
    dayfirst = c2.checkbox("Day-first timestamps (DD/MM/YYYY)", value=False)

    submitted = st.form_submit_button("Apply mapping", type="primary")

if submitted:
    mapping = {k: (None if v == "(none)" else v) for k, v in values.items()}
    schema_map = SchemaMap(**mapping, temp_unit=temp_unit, timestamp_dayfirst=dayfirst)
    try:
        ingestor = DatasetIngestor()
        mapped, report = ingestor.ingest(raw, schema_map, filename=st.session_state.get("filename", "upload.csv"))
        st.session_state["schema_map"] = schema_map.model_dump()
        st.session_state["mapped_df"] = mapped
        st.session_state["scored_df"] = None
        st.session_state["batch_id"] = None
        st.success(f"Mapped and normalized {len(mapped)} rows.")
        if report.parse_warnings:
            st.warning("Normalization warnings:\n- " + "\n- ".join(report.parse_warnings))
    except (SchemaError, IngestError) as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Unexpected error during mapping: {e}")

mapped = st.session_state.get("mapped_df")
if mapped is not None:
    st.markdown("### Normalized preview")
    st.dataframe(mapped.head(25), width="stretch")
    st.info("Next: open **3. Scan** to run the detectors.")
