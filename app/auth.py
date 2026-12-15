"""Shared-password access gate for the hosted prototype.

The password is read from Streamlit secrets (`auth.password`) on Streamlit Cloud,
or from the `HDPD_PASSWORD` environment variable locally. If neither is set,
the app fails closed instead of serving an unprotected page.
"""
from __future__ import annotations

import hmac
import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

SESSION_KEY = "hdpd_authenticated"


def configured_password() -> str | None:
    """Return the configured shared password, preferring Streamlit secrets."""
    try:
        secret = st.secrets.get("auth", {}).get("password")
    except StreamlitSecretNotFoundError:
        secret = None
    if secret:
        return str(secret)
    return os.environ.get("HDPD_PASSWORD") or None


def require_login() -> None:
    """Block the page until the visitor enters the shared password."""
    password = configured_password()
    if not password:
        st.error(
            "Access is not configured. Set the `HDPD_PASSWORD` environment variable "
            "or add `auth.password` to Streamlit secrets."
        )
        st.stop()

    if st.session_state.get(SESSION_KEY):
        return

    st.markdown("## 🔒 Restricted access")
    st.caption("Research prototype. Enter the shared demo password to continue.")
    with st.form("hdpd_login"):
        entered = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Unlock")
    if submitted:
        if hmac.compare_digest(entered, password):
            st.session_state[SESSION_KEY] = True
            st.rerun()
        st.error("Incorrect password.")
    st.stop()


def logout_button() -> None:
    """Render a sidebar sign-out button for authenticated visitors."""
    if not st.session_state.get(SESSION_KEY):
        return
    if st.sidebar.button("Sign out", use_container_width=False):
        st.session_state[SESSION_KEY] = False
        st.rerun()
