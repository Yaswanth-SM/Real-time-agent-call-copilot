"""Consistent dark-navy enterprise SaaS styling and UI helpers."""

from __future__ import annotations

import html

import streamlit as st

DARK_SAAS_CSS = """
<style>
.stApp {
    background-color: #070B14;
    color: #F8FAFC;
}
[data-testid="stSidebar"] {
    background-color: #0B1120;
    border-right: 1px solid #1E293B;
}
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 1540px;
}
.ziro-header {
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    box-shadow: 0 4px 16px rgba(2, 6, 23, 0.45);
}
.ziro-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.01em;
}
.ziro-sub {
    font-size: 0.82rem;
    color: #94A3B8;
}
.ziro-card {
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
    box-shadow: 0 2px 10px rgba(2, 6, 23, 0.35);
}
.ziro-card-blue {
    border-left: 4px solid #3B82F6;
}
.ziro-card-purple {
    border-left: 4px solid #8B5CF6;
}
.ziro-card-red {
    border-left: 4px solid #EF4444;
    background: #1C0F16;
}
.ziro-card-yellow {
    border-left: 4px solid #F59E0B;
    background: #1B160B;
}
.ziro-card-green {
    border-left: 4px solid #10B981;
    background: #0B1D18;
}
.ziro-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94A3B8;
    font-weight: 700;
    margin-bottom: 5px;
}
.ziro-value {
    font-size: 0.95rem;
    color: #F1F5F9;
    line-height: 1.48;
}
.kpi-card {
    background: #0F172A;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 2px 10px rgba(2, 6, 23, 0.35);
}
.kpi-val {
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 2px;
}
.kpi-sub {
    font-size: 0.76rem;
    color: #94A3B8;
    margin-top: 2px;
}
.pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.pill-green {
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #34D399;
}
.pill-yellow {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.45);
    color: #FBBF24;
}
.pill-red {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.5);
    color: #F87171;
}
.pill-blue {
    background: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.45);
    color: #60A5FA;
}
.pill-purple {
    background: rgba(139, 92, 246, 0.16);
    border: 1px solid rgba(139, 92, 246, 0.45);
    color: #C4B5FD;
}
.pill-slate {
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.35);
    color: #CBD5E1;
}
.chat-wrap {
    max-height: 430px;
    overflow-y: auto;
    padding: 6px 4px;
}
.bubble-cust {
    background: #131C31;
    border: 1px solid #26334D;
    border-radius: 12px 12px 12px 4px;
    padding: 10px 13px;
    color: #E2E8F0;
    font-size: 0.89rem;
    line-height: 1.45;
    margin-bottom: 4px;
}
.bubble-agent {
    background: #1D4ED8;
    border: 1px solid #3B82F6;
    border-radius: 12px 12px 4px 12px;
    padding: 10px 13px;
    color: #FFFFFF;
    font-size: 0.89rem;
    line-height: 1.45;
    margin-bottom: 4px;
}
.msg-meta {
    font-size: 0.72rem;
    color: #94A3B8;
    margin-bottom: 10px;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(DARK_SAAS_CSS, unsafe_allow_html=True)


def status_pill(text: str, variant: str = "blue") -> str:
    return f'<span class="pill pill-{variant}">{html.escape(text)}</span>'


def lifecycle_variant(status: str) -> str:
    return {
        "Waiting for input": "slate",
        "Processing": "blue",
        "Completed": "green",
        "Failed": "red",
        "Requires human review": "yellow",
    }.get(status, "slate")


def severity_variant(color: str) -> str:
    return {"Green": "green", "Yellow": "yellow", "Red": "red"}.get(color, "slate")
