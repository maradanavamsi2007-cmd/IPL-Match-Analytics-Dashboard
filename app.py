"""IPL Match Analytics Dashboard — main Streamlit entrypoint."""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="IPL Match Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.data_loader import load_model_metrics, load_summary_stats
from src.pages import match_simulator, model_lab, overview, player_intel, team_intel
from src.ui_components import inject_css

NAV_ITEMS = [
    "Overview",
    "Team Intelligence",
    "Player Intelligence",
    "Match Simulator",
    "Data Science & Model Lab",
]

NAV_LABELS = {
    "Overview": "Overview",
    "Team Intelligence": "Team Intelligence",
    "Player Intelligence": "Player Intelligence",
    "Match Simulator": "Match Simulator",
    "Data Science & Model Lab": "Data Science & Model Lab",
}


def main() -> None:
    inject_css()

    # Handle programmatic navigation from Overview CTA
    if "nav_target" in st.session_state:
        st.session_state["sidebar_nav"] = st.session_state.pop("nav_target")
    if "sidebar_nav" not in st.session_state:
        st.session_state["sidebar_nav"] = "Overview"

    stats = load_summary_stats()
    metrics = load_model_metrics()

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-title">IPL Match Analytics</div>
                <div class="brand-sub">Sports Intelligence Platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            "<div style='font-size:0.68rem;font-weight:700;letter-spacing:0.10em;color:#64748B;text-transform:uppercase;margin:0 0 8px 4px;'>Navigation</div>",
            unsafe_allow_html=True,
        )
        selected = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            label_visibility="collapsed",
            key="sidebar_nav",
        )

        st.markdown(
            f"""
            <div class="sidebar-meta">
                <span class="meta-label">Dataset Coverage</span>
                <strong>Seasons:</strong> 2008 – 2023 ({stats['seasons_count']})<br/>
                <strong>Matches:</strong> {stats['total_matches']:,}<br/>
                <strong>Deliveries:</strong> {stats['total_deliveries']:,}<br/>
                <strong>Venues:</strong> {stats['venues_count']} · <strong>Teams:</strong> {stats['teams_count']}<br/>
                <strong>Active Model:</strong> {metrics['selected_model']}
            </div>
            """,
            unsafe_allow_html=True,
        )

    if selected == "Overview":
        overview.render()
    elif selected == "Team Intelligence":
        team_intel.render()
    elif selected == "Player Intelligence":
        player_intel.render()
    elif selected == "Match Simulator":
        match_simulator.render()
    elif selected == "Data Science & Model Lab":
        model_lab.render()


if __name__ == "__main__":
    main()
