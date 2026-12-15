"""Streamlit entry point."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.auth import logout_button, require_login
from app.state import init_state
from app.components.ui import inject_css, disclaimer
from core.config import settings

st.set_page_config(
    page_title="HealthData Poisoning Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

require_login()
init_state()
inject_css()

with st.sidebar:
    st.markdown("## 🛡️ HDPD")
    st.caption("HealthData Poisoning Detector")
    st.markdown("---")
    role = st.selectbox("Role", ["Analyst", "Admin"], index=0 if st.session_state.role == "Analyst" else 1)
    st.session_state.role = role
    st.markdown("---")
    st.caption("Workflow")
    st.page_link("main.py", label="Home")
    st.page_link("pages/1_Upload.py", label="1. Upload")
    st.page_link("pages/2_Schema_Map.py", label="2. Schema Map")
    st.page_link("pages/3_Scan.py", label="3. Scan")
    st.page_link("pages/4_Overview.py", label="4. Overview")
    st.page_link("pages/5_Quarantine_Review.py", label="5. Quarantine Review")
    st.page_link("pages/6_Export.py", label="6. Export")
    st.page_link("pages/7_Evaluation.py", label="7. Evaluation")
    st.page_link("pages/8_Audit_Log.py", label="8. Audit Log")
    st.markdown("---")
    st.caption(f"τ = {st.session_state.tau:.2f} · Seed {settings.seed}")
    logout_button()

st.markdown("# HealthData Poisoning Detector")
st.markdown(
    "A local pre-processing firewall for tabular medical data. "
    "It scans records for poisoning signals, assigns risk scores, and routes suspicious rows to quarantine."
)
disclaimer()

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("### 1. Ingest")
    st.write("Upload a CSV, map columns to the canonical schema, and normalize units/timestamps.")
with col2:
    st.markdown("### 2. Detect")
    st.write("Run rule checks, Isolation Forest, and an Autoencoder. Each record gets a risk score and reason tags.")
with col3:
    st.markdown("### 3. Review")
    st.write("Review quarantined records, override false positives (Admin), and export verified clean data.")

st.markdown("---")
st.info(
    "Start with **1. Upload**. For a quick demo, use the sample generator on the Upload page to create synthetic data, "
    "then train a baseline from the Scan page."
)

st.markdown("#### Current session")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Role", st.session_state.role)
c2.metric("Batch", st.session_state.batch_id or "—")
c3.metric("Rows loaded", len(st.session_state.mapped_df) if st.session_state.mapped_df is not None else 0)
c4.metric("Scored", "Yes" if st.session_state.scored_df is not None else "No")
