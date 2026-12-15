from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    px = None
    go = None
    PLOTLY_AVAILABLE = False

from app.auth import require_login
from app.state import init_state
from app.components.ui import inject_css, disclaimer, metric_card

st.set_page_config(page_title="Overview - HDPD", page_icon="🛡️", layout="wide")
require_login()
init_state()
inject_css()
st.markdown("# 4. Overview")
disclaimer()

scored = st.session_state.get("scored_df")
if scored is None:
    st.warning("No scan results. Run a scan first.")
    st.stop()

total = len(scored)
flagged = int(scored["flagged"].sum())
clean = total - flagged
integrity = (clean / total * 100) if total else 0

c1, c2, c3, c4 = st.columns(4)
with c1: metric_card("Total records", str(total))
with c2: metric_card("Clean", str(clean))
with c3: metric_card("Quarantined", str(flagged))
with c4: metric_card("Integrity %", f"{integrity:.1f}%")
st.markdown("")

# Score histogram
st.markdown("### Risk score distribution")
tau = float(st.session_state.get("tau", 0.6))
if PLOTLY_AVAILABLE:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=scored["risk"], nbinsx=40, marker_color="#0F766E", name="Risk score"))
    fig.add_vline(x=tau, line_dash="dash", line_color="#DC2626", annotation_text=f"τ = {tau:.2f}")
    fig.update_layout(
        xaxis_title="R(x) risk score", yaxis_title="Count",
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        margin=dict(l=20, r=20, t=20, b=20),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", range=[0, 1])
    fig.update_yaxes(gridcolor="#E2E8F0")
    st.plotly_chart(fig, width="stretch")
else:
    st.bar_chart(scored["risk"].value_counts(bins=20).sort_index())
    st.caption(f"Threshold τ = {tau:.2f} (install plotly for full chart).")

# Reason tags
st.markdown("### Reason tag breakdown")
tags = []
for tlist in scored.loc[scored["flagged"], "tags"]:
    if isinstance(tlist, list):
        tags.extend(tlist)
if tags:
    tag_counts = pd.Series(tags).value_counts().reset_index()
    tag_counts.columns = ["Reason", "Count"]
    top = tag_counts.head(12).sort_values("Count")
    if PLOTLY_AVAILABLE:
        fig2 = px.bar(top, x="Count", y="Reason", orientation="h",
                      color_discrete_sequence=["#F59E0B"])
        fig2.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", margin=dict(l=20, r=20, t=10, b=20))
        fig2.update_xaxes(gridcolor="#E2E8F0")
        st.plotly_chart(fig2, width="stretch")
    else:
        st.dataframe(top, width="stretch", hide_index=True)
else:
    st.info("No flagged records, so there are no reason tags to show.")

# Detector contributions
st.markdown("### Detector score summary (flagged rows)")
flagged_df = scored[scored["flagged"]]
if not flagged_df.empty:
    avg = {
        "Isolation Forest": float(flagged_df["s_if"].mean()),
        "Autoencoder": float(flagged_df["s_ae"].mean()),
        "Clinical Rules": float(flagged_df["s_rule"].mean()),
        "Ensemble R(x)": float(flagged_df["risk"].mean()),
    }
    ddf = pd.DataFrame({"Detector": list(avg.keys()), "Average score": list(avg.values())})
    if PLOTLY_AVAILABLE:
        fig3 = px.bar(ddf, x="Detector", y="Average score", color="Detector",
                      color_discrete_map={"Isolation Forest": "#0EA5E9", "Autoencoder": "#8B5CF6", "Clinical Rules": "#F59E0B", "Ensemble R(x)": "#0F766E"})
        fig3.update_layout(showlegend=False, plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", margin=dict(l=20,r=20,t=10,b=20), yaxis_range=[0,1])
        fig3.update_yaxes(gridcolor="#E2E8F0")
        st.plotly_chart(fig3, width="stretch")
    else:
        st.dataframe(ddf, width="stretch", hide_index=True)
else:
    st.info("No quarantined rows to summarize.")
