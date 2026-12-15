"""Small UI helpers."""
from __future__ import annotations

import streamlit as st


DISCLAIMER = "Research prototype. Not a medical device. Flags require human review."


def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* Offline by design: use locally available fonts only. */
        html, body, [class*="css"]  { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }
        .block-container { padding-top: 1.2rem; max-width: 1200px; }
        .disclaimer-bar {
            background: #EFF6FF; border-left: 4px solid #2563EB; color: #1E3A8A;
            padding: 10px 14px; border-radius: 8px; font-size: 0.92rem; margin-bottom: 1rem;
        }
        .metric-card {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
            padding: 16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,.06);
        }
        .metric-label { color: #64748B; font-size: 13px; margin-bottom: 4px; }
        .metric-value { color: #0F172A; font-size: 28px; font-weight: 700; font-variant-numeric: tabular-nums; }
        .tag-chip {
            display: inline-block; padding: 2px 10px; border-radius: 999px; margin: 2px 4px 2px 0;
            font-size: 12px; font-family: 'JetBrains Mono', ui-monospace, monospace;
            background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A;
        }
        .tag-hard { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
        .small-muted { color: #64748B; font-size: 13px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def disclaimer() -> None:
    st.markdown(f'<div class="disclaimer-bar"><strong>Notice:</strong> {DISCLAIMER}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""<div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def tag_chips(tags: list[str]) -> str:
    if not tags:
        return "<span class='small-muted'>No tags</span>"
    html = []
    hard_keywords = ["Impossible", "Out-of-range", "Exact duplicate"]
    for t in tags:
        cls = "tag-chip tag-hard" if any(k.lower() in t.lower() for k in hard_keywords) else "tag-chip"
        html.append(f"<span class='{cls}'>{t}</span>")
    return "".join(html)
