from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd

from app.auth import require_login
from app.state import init_state, is_admin
from app.components.ui import inject_css, disclaimer, tag_chips
from data_layer.repository import Repository

st.set_page_config(page_title="Quarantine Review - HDPD", page_icon="🛡️", layout="wide")
require_login()
init_state()
inject_css()
st.markdown("# 5. Quarantine Review")
disclaimer()

scored = st.session_state.get("scored_df")
batch_id = st.session_state.get("batch_id")
if scored is None or batch_id is None:
    st.warning("No scan results. Run a scan first.")
    st.stop()

repo = Repository()
q_rows = repo.list_quarantine(batch_id=batch_id)
clean_rows = repo.list_clean(batch_id=batch_id)

st.caption(f"Batch `{batch_id}` · Quarantined: {len(q_rows)} · Clean: {len(clean_rows)}")

# build table
if q_rows:
    table = []
    for r in q_rows:
        p = r.get("payload", {}) or {}
        table.append({
            "record_id": r["record_id"],
            "patient_id": p.get("patient_id"),
            "risk": r["risk"],
            "status": r["status"],
            "tags": r.get("tags", []),
            "hr": p.get("hr"), "sbp": p.get("sbp"), "dbp": p.get("dbp"), "temp_c": p.get("temp_c"), "spo2": p.get("spo2"),
            "admit_ts": p.get("admit_ts"), "discharge_ts": p.get("discharge_ts"),
        })
    qdf = pd.DataFrame(table).sort_values("risk", ascending=False)
else:
    qdf = pd.DataFrame(columns=["record_id","patient_id","risk","status","tags"])

# Filters
f1, f2, f3 = st.columns([2,1,1])
with f1:
    search = st.text_input("Search record/patient ID", "")
with f2:
    status_filter = st.selectbox("Status", ["All", "pending", "overridden", "confirmed"])
with f3:
    min_risk = st.slider("Min risk", 0.0, 1.0, 0.0, 0.01)

view = qdf.copy()
if not view.empty:
    if search:
        s = search.lower().strip()
        view = view[view["record_id"].astype(str).str.lower().str.contains(s) | view["patient_id"].astype(str).str.lower().str.contains(s)]
    if status_filter != "All":
        view = view[view["status"] == status_filter]
    view = view[view["risk"] >= min_risk]

st.markdown("### Quarantined records")
st.dataframe(
    view.drop(columns=["tags"], errors="ignore"),
    width="stretch",
    hide_index=True,
)

# Detail / override
st.markdown("### Record detail")
if view.empty:
    st.info("No records match the current filters.")
else:
    selected = st.selectbox("Select record", view["record_id"].tolist())
    row = view[view["record_id"] == selected].iloc[0].to_dict()
    # get full payload
    full = next((r for r in q_rows if r["record_id"] == selected), None)
    payload = (full or {}).get("payload", {})

    d1, d2 = st.columns([1, 1])
    with d1:
        st.markdown(f"**Record:** `{selected}`")
        st.markdown(f"**Risk:** `{row['risk']:.3f}`  |  **Status:** `{row['status']}`")
        st.markdown("**Reason tags:**")
        st.markdown(tag_chips(row.get("tags", [])), unsafe_allow_html=True)
        st.markdown("**Key values**")
        keys = ["patient_id","age","sex","hr","sbp","dbp","temp_c","spo2","rr","admit_ts","diag_ts","med_ts","discharge_ts"]
        st.json({k: payload.get(k) for k in keys if k in payload})
    with d2:
        st.markdown("**Detector scores**")
        st.write({
            "s_if": payload.get("s_if"),
            "s_ae": payload.get("s_ae"),
            "s_rule": payload.get("s_rule"),
            "risk": payload.get("risk"),
        })
        ae_top = payload.get("ae_top_features", {})
        if ae_top:
            st.markdown("**Top AE feature deviations**")
            st.json(ae_top)

        st.markdown("**Admin action**")
        if not is_admin():
            st.info("Admin role required to override records.")
        else:
            if row["status"] == "overridden":
                st.success("This record was already overridden to Clean.")
            else:
                if st.button("Override: move to Clean", type="primary"):
                    ok = repo.override_to_clean(selected, actor_role="Admin", batch_id=batch_id)
                    if ok:
                        # update session scored_df too
                        sdf = st.session_state.get("scored_df")
                        if sdf is not None and "record_id" in sdf.columns:
                            mask = sdf["record_id"].astype(str) == str(selected)
                            sdf.loc[mask, "flagged"] = False
                            sdf.loc[mask, "decision"] = "Clean"
                            sdf.loc[mask, "override"] = True
                            st.session_state["scored_df"] = sdf
                        st.success(f"Record {selected} moved to Clean. Audit log updated.")
                        st.rerun()
                    else:
                        st.error("Override failed. Record not found.")
