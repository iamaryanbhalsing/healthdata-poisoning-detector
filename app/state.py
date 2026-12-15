"""Session state helpers."""
from __future__ import annotations

import streamlit as st

from core.config import settings


DEFAULTS = {
    "role": "Analyst",  # Analyst | Admin
    "batch_id": None,
    "filename": None,
    "raw_df": None,
    "mapped_df": None,
    "scored_df": None,
    "schema_map": None,
    "tau": settings.tau,
    "last_report": None,
}


def init_state() -> None:
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def is_admin() -> bool:
    return st.session_state.get("role") == "Admin"
