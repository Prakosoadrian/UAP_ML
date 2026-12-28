"""Shared UI components and CSS injection for EduPredict AI pages."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import BRAND_NAME, BRAND_TAGLINE, PROJECT_ROOT
from src.model_loader import get_model_status_summary

CSS_PATH: Path = PROJECT_ROOT / "assets" / "styles.css"


def apply_design_system() -> None:
    """Inject custom EdTech SaaS CSS and configure clean page defaults."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render minimal brand header and live model status in the sidebar."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="ep-sidebar-brand">
                <div class="ep-brand-mark">EP</div>
                <div>
                    <div class="ep-brand-title">{BRAND_NAME}</div>
                    <div class="ep-brand-sub">{BRAND_TAGLINE}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="ep-sidebar-label">Runtime Model Status</div>', unsafe_allow_html=True)
        status = get_model_status_summary()
        for name, info in status.items():
            badge_cls = "ep-dot-ok" if info["available"] else "ep-dot-warn"
            state_text = "Ready" if info["available"] else "Unavailable"
            st.markdown(
                f"""
                <div class="ep-status-row">
                    <span class="ep-status-name">{name}</span>
                    <span class="ep-status-badge"><span class="{badge_cls}"></span>{state_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("---")
        st.caption(
            "Inference uses saved artifacts only. "
            "No student input is stored or logged."
        )


def render_page_header(title: str, subtitle: str, eyebrow: str = "EDUPREDICT AI") -> None:
    """Render consistent SaaS-grade page header."""
    st.markdown(
        f"""
        <div class="ep-page-header">
            <div class="ep-eyebrow">{eyebrow}</div>
            <h1 class="ep-page-title">{title}</h1>
            <p class="ep-page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, meta: str = "") -> None:
    """Render a restrained, single-purpose KPI card."""
    meta_html = f'<div class="ep-kpi-meta">{meta}</div>' if meta else ""
    st.markdown(
        f"""
        <div class="ep-kpi-card">
            <div class="ep-kpi-label">{label}</div>
            <div class="ep-kpi-value">{value}</div>
            {meta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
