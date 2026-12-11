"""Shared CSS styling and UI helpers for a polished executive Streamlit theme."""
from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
/* Clean layout spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Executive Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 41, 59, 0.92) 60%, rgba(14, 116, 144, 0.28) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
}
.hero-badge {
    display: inline-block;
    background: rgba(56, 189, 248, 0.14);
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 999px;
    padding: 0.2rem 0.75rem;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}
.hero-title {
    font-size: 2rem;
    font-weight: 800;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.2;
}
.hero-subtitle {
    color: #CBD5E1;
    font-size: 0.98rem;
    margin-top: 0.45rem;
    margin-bottom: 0;
}

/* Polished KPI Metric Cards */
div[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.18);
    transition: border-color 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: rgba(56, 189, 248, 0.48);
}
div[data-testid="stMetricLabel"] {
    color: #94A3B8;
    font-size: 0.84rem;
    font-weight: 600;
}
div[data-testid="stMetricValue"] {
    color: #F8FAFC;
    font-weight: 700;
}

/* Form & Co-Pilot Cards */
div[data-testid="stForm"] {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 16px;
    padding: 1.35rem 1.4rem;
}

.risk-card {
    border-radius: 14px;
    padding: 1.15rem 1.35rem;
    margin-bottom: 1rem;
    background: rgba(30, 41, 59, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.22);
}
.risk-low { border-left: 5px solid #22C55E; }
.risk-moderate { border-left: 5px solid #F59E0B; }
.risk-high { border-left: 5px solid #EF4444; }

.section-header {
    font-size: 1.2rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 0.5rem;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
</style>
"""


def apply_custom_theme() -> None:
    """Inject consistent dark SaaS styling across Streamlit pages."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(badge: str, title: str, subtitle: str) -> None:
    """Render an executive hero header banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge}</div>
            <h1 class="hero-title">{title}</h1>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig):
    """Apply consistent transparent dark-theme layout to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20, r=20, t=48, b=24),
    )
    return fig
