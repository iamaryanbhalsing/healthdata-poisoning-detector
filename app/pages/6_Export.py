from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import io
import pandas as pd
import streamlit as st

from app.auth import require_login
from app.state import init_state
from app.components.ui import inject_css, disclaimer
from data_layer.repository import Repository

st.set_page_config(page_title="Export - HDPD", page_icon="🛡️", layout="wide")
require_login()
init_state()
inject_css()
st.markdown("# 6. Export")
disclaimer()

batch_id = st.session_state.get("batch_id")
scored = st.session_state.get("scored_df")
if batch_id is None or scored is None:
    st.warning("No scan results. Run a scan first.")
    st.stop()

repo = Repository()
clean_rows = repo.list_clean(batch_id=batch_id)
quarantine_rows = repo.list_quarantine(batch_id=batch_id)

st.write(f"Batch `{batch_id}`: {len(clean_rows)} clean rows available for export, {len([q for q in quarantine_rows if q['status']!='overridden'])} still quarantined.")

def payloads_to_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([r.get("payload", {}) for r in rows])
    # keep main canonical columns first
    front = [c for c in ["record_id","patient_id","age","sex","hr","sbp","dbp","temp_c","spo2","rr","admit_ts","diag_ts","med_ts","discharge_ts","diagnosis_code","site_id","risk","tags","source"] if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    return df[front + rest] if front else df


def sanitize_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    # Guard against CSV injection in spreadsheet tools
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].apply(_sanitize_cell)
    return out


def _sanitize_cell(v):
    if not isinstance(v, str):
        return v
    if v.startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


clean_df = sanitize_for_csv(payloads_to_df(clean_rows))

st.caption("CSV export is sanitized for spreadsheet formula injection (=,+,-,@ prefixes).")
st.markdown("### Clean export preview")
if clean_df.empty:
    st.warning("No clean rows to export.")
else:
    st.dataframe(clean_df.head(30), width="stretch")
    csv = clean_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download clean CSV",
        data=csv,
        file_name=f"clean_{batch_id}.csv",
        mime="text/csv",
        type="primary",
    )
    if st.button("Log export action"):
        repo.log(st.session_state.get("role", "Analyst"), "export_clean_csv", batch_id=batch_id,
                 detail={"rows_exported": len(clean_df)})
        st.success("Export logged to audit log.")

st.markdown("### Quarantine (for review only)")
q_df = sanitize_for_csv(payloads_to_df(quarantine_rows))
if q_df.empty:
    st.info("No quarantined rows.")
else:
    st.dataframe(q_df.head(30), width="stretch")
