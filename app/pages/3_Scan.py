from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uuid
import streamlit as st
import pandas as pd

from app.auth import require_login
from app.state import init_state
from app.components.ui import inject_css, disclaimer
from core.config import settings
from core.scoring import fit_baseline, save_artifacts, load_artifacts, score_dataset, model_paths
from core.errors import ModelNotReadyError
from core.features import build_features
from data_layer.repository import Repository
from simulation.generate_clean import generate_clean_ehr

st.set_page_config(page_title="Scan - HDPD", page_icon="🛡️", layout="wide")
require_login()
init_state()
inject_css()
st.markdown("# 3. Scan")
disclaimer()

mapped = st.session_state.get("mapped_df")
if mapped is None:
    st.warning("No mapped data. Go to **2. Schema Map** first.")
    st.stop()

st.write(f"Ready to scan **{len(mapped)}** rows from `{st.session_state.get('filename','upload')}`.")

# Model status
paths = model_paths()
model_ready = all(p.exists() for p in paths.values())
st.markdown("### Baseline model")
if model_ready:
    st.success("Baseline artifacts found.")
else:
    st.warning("No baseline model artifacts found. Train a baseline before scanning.")

c1, c2 = st.columns(2)
with c1:
    train_n = st.number_input("Clean reference rows for training", min_value=500, max_value=20000, value=5000, step=500)
    if st.button("Train baseline on synthetic clean data"):
        with st.spinner("Generating clean reference and training models..."):
            clean = generate_clean_ehr(n=int(train_n), seed=settings.seed)
            artifacts = fit_baseline(clean)
            settings.ensure_dirs()
            save_artifacts(artifacts)
        st.success("Baseline trained and saved to models/.")
        st.rerun()

with c2:
    st.markdown("#### Scan settings")
    tau = st.slider("Risk threshold (τ)", 0.05, 0.95, float(st.session_state.get("tau", settings.tau)), 0.01)
    st.session_state["tau"] = tau
    st.caption("Admin can tune τ. Higher τ = fewer flags (lower recall, lower FPR).")

if st.button("Run scan", type="primary", disabled=not model_ready):
    try:
        artifacts = load_artifacts()
    except ModelNotReadyError as e:
        st.error(str(e))
        st.stop()

    progress = st.progress(0, text="Starting scan...")
    # Step 1 features
    progress.progress(15, text="Building features...")
    # Step 2 scoring
    progress.progress(35, text="Running detectors...")
    try:
        scored = score_dataset(mapped, artifacts, tau=tau)
    except Exception as e:
        st.error(f"Scan failed: {e}")
        st.stop()
    progress.progress(75, text="Saving results...")

    batch_id = uuid.uuid4().hex[:10]
    repo = Repository()
    repo.create_batch(
        batch_id=batch_id,
        filename=st.session_state.get("filename", "upload.csv"),
        rows=len(scored),
        tau=tau,
        weights={"if": settings.weight_if, "ae": settings.weight_ae, "rule": settings.weight_rule},
        model_version="v0-prototype",
    )
    # save staging (basic mapped cols)
    repo.save_staging(batch_id, mapped)
    repo.save_scores_and_route(batch_id, scored)
    repo.log(st.session_state.get("role", "Analyst"), "scan", batch_id=batch_id,
             detail={"rows": len(scored), "tau": tau, "flagged": int(scored["flagged"].sum())})

    st.session_state["batch_id"] = batch_id
    st.session_state["scored_df"] = scored
    progress.progress(100, text="Scan complete.")

    flagged = int(scored["flagged"].sum())
    clean = len(scored) - flagged
    st.success(f"Scan complete. Batch `{batch_id}`: {clean} clean, {flagged} quarantined.")
    st.info("Next: open **4. Overview** or **5. Quarantine Review**.")

scored = st.session_state.get("scored_df")
if scored is not None:
    st.markdown("### Scan summary")
    total = len(scored)
    flagged = int(scored["flagged"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", total)
    c2.metric("Clean", total - flagged)
    c3.metric("Quarantined", flagged)
    c4.metric("Integrity %", f"{((total-flagged)/total*100):.1f}%")
    st.dataframe(
        scored[["record_id", "patient_id", "risk", "s_if", "s_ae", "s_rule", "decision", "tags"]].head(30),
        width="stretch",
    )
