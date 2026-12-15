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
from app.components.ui import inject_css, disclaimer
from data_layer.repository import Repository

st.set_page_config(page_title="Audit Log - HDPD", page_icon="🛡️", layout="wide")
require_login()
init_state()
inject_css()
st.markdown("# 8. Audit Log")
disclaimer()

if not is_admin():
    st.warning("Audit log is visible to Admin role only. Switch role in the sidebar.")
    st.stop()

repo = Repository()
rows = repo.list_audit(limit=500)
if not rows:
    st.info("No audit events yet.")
else:
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)
