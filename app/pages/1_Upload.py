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
from core.ingestion import DatasetIngestor
from core.config import settings
from core.errors import IngestError
from simulation.generate_clean import generate_clean_ehr
from simulation.inject_poison import inject_poison

st.set_page_config(page_title="Upload - HDPD", page_icon="🛡️", layout="wide")
require_login()
init_state()
inject_css()
st.markdown("# 1. Upload")
disclaimer()

st.write("Upload a CSV file (synthetic/demo data only). The prototype validates the file locally and never sends data anywhere.")
st.caption(f"Maximum upload size: {settings.max_upload_mb} MB.")

col_a, col_b = st.columns([2, 1])
with col_a:
    uploaded = st.file_uploader("CSV file", type=["csv"], accept_multiple_files=False)
with col_b:
    st.markdown("#### Demo data")
    demo_n = st.number_input("Rows", min_value=100, max_value=20000, value=1000, step=100)
    demo_rate = st.slider("Poison rate", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
    if st.button("Generate demo dataset"):
        clean = generate_clean_ehr(n=int(demo_n), seed=42)
        poisoned, truth = inject_poison(clean, rate=float(demo_rate), seed=42)
        st.session_state["raw_df"] = poisoned
        st.session_state["filename"] = f"demo_poisoned_{int(demo_rate*100)}pct.csv"
        st.session_state["demo_truth_df"] = truth
        st.session_state["mapped_df"] = None
        st.session_state["scored_df"] = None
        st.session_state["batch_id"] = None
        st.success(f"Generated {len(poisoned)} rows ({len(truth[truth['is_poison']==1])} poisoned). Go to Schema Map.")

if uploaded is not None:
    try:
        ingestor = DatasetIngestor()
        df = ingestor.load(uploaded, filename=uploaded.name)
        st.session_state["raw_df"] = df
        st.session_state["filename"] = uploaded.name
        st.session_state["mapped_df"] = None
        st.session_state["scored_df"] = None
        st.session_state["batch_id"] = None
        st.success(f"Loaded {len(df)} rows and {len(df.columns)} columns from {uploaded.name}.")
    except IngestError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Unexpected error while reading the file: {e}")

raw = st.session_state.get("raw_df")
if raw is not None:
    st.markdown("### Preview")
    st.caption(f"File: {st.session_state.get('filename', 'unknown')} · Rows: {len(raw)} · Columns: {len(raw.columns)}")
    st.dataframe(raw.head(25), width="stretch")
    st.markdown("### Columns")
    st.code(", ".join([str(c) for c in raw.columns]))
    st.info("Next: open **2. Schema Map** to map these columns to the canonical schema.")
else:
    st.warning("No file loaded yet. Upload a CSV or generate demo data.")
