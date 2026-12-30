"""Page 1: Overview — real IPL KPIs, interactive scoring trends, phase analysis, and strategic insights."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS
from src.data_loader import load_matches, load_over_stats, load_season_stats, load_summary_stats
from src.ui_components import (
    apply_plotly_theme,
    render_insight_card,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


def render() -> None:
    stats = load_summary_stats()
    matches = load_matches()
    seasons = load_season_stats()
    overs = load_over_stats()

    render_page_header(
        eyebrow="Executive Overview",
        title="IPL Match Analytics Dashboard",
        subtitle="Turning Every Ball Into Actionable Intelligence across 16 IPL seasons (2008–2023).",
        badge_label="Coverage",
        badge_value=f"{stats['date_min']} to {stats['date_max']}",
    )

    # Top KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Matches Analyzed", f"{stats['total_matches']:,}", f"{stats['seasons_count']} IPL seasons", "teal")
    with k2:
        render_kpi_card("Deliveries Processed", f"{stats['total_deliveries']:,}", f"{stats['valid_deliveries']:,} legal balls", "teal")
    with k3:
        render_kpi_card("Chase Win Rate", f"{stats['chase_win_pct']:.1f}%", f"{stats['chase_wins']} won / {stats['defend_wins']} defended", "gold")
    with k4:
        render_kpi_card("Avg 1st Innings Score", f"{stats['avg_first_innings']:.1f}", f"Avg 2nd inn: {stats['avg_second_innings']:.1f}", "neutral")
    with k5:
        render_kpi_card("Boundaries Struck", f"{stats['total_fours'] + stats['total_sixes']:,}", f"{stats['total_fours']:,} fours · {stats['total_sixes']:,} sixes", "gold")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Hero CTA bar linking directly to Match Simulator
    cta_l, cta_r = st.columns([3.4, 1.2])
    with cta_l:
        st.markdown(
            f"""
            <div style="background:{COLORS['card']};border:1px solid {COLORS['border']};border-left:4px solid {COLORS['gold']};
                        border-radius:10px;padding:14px 18px;">
                <div style="font-size:0.74rem;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:{COLORS['gold']};">
                    Flagship Interactive Module
                </div>
                <div style="font-size:1.02rem;font-weight:700;color:{COLORS['text']};margin-top:2px;">
                    Second-Innings Live Win Probability &amp; What-If Match Simulator
                </div>
                <div style="font-size:0.82rem;color:{COLORS['muted']};margin-top:2px;">
                    Step through Dot Balls, Boundaries, and Wickets with real ML win probabilities and Logistic Regression factor explanations.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cta_r:
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        if st.button("Open Match Simulator", type="primary", use_container_width=True):
            st.session_state["nav_target"] = "Match Simulator"
            st.rerun()

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Season Scoring Trend + Chase Win %
    c1, c2 = st.columns([1.35, 1])
    with c1:
        fig_season = go.Figure()
        fig_season.add_trace(
            go.Scatter(
                x=seasons["Season"],
                y=seasons["avg_inn1_score"],
                name="1st Innings Avg",
                mode="lines+markers",
                line=dict(color=COLORS["gold"], width=2.5),
                marker=dict(size=7),
            )
        )
        fig_season.add_trace(
            go.Scatter(
                x=seasons["Season"],
                y=seasons["avg_inn2_score"],
                name="2nd Innings Avg",
                mode="lines+markers",
                line=dict(color=COLORS["teal"], width=2.5),
                marker=dict(size=7),
            )
        )
        fig_season.update_xaxes(title="Season", dtick=1)
        fig_season.update_yaxes(title="Average Runs per Innings")
        apply_plotly_theme(fig_season, height=340, title="Average Innings Score by Season")
        st.plotly_chart(fig_season, use_container_width=True, config={"displayModeBar": False})

    with c2:
        fig_chase = go.Figure()
        bar_colors = [COLORS["teal"] if v >= 50 else COLORS["gold"] for v in seasons["chase_win_pct"]]
        fig_chase.add_trace(
            go.Bar(
                x=seasons["Season"],
                y=seasons["chase_win_pct"],
                marker_color=bar_colors,
                text=[f"{v:.0f}%" for v in seasons["chase_win_pct"]],
                textposition="outside",
                textfont=dict(size=10, color=COLORS["muted"]),
                name="Chase Win %",
            )
        )
        fig_chase.add_hline(y=50, line_dash="dash", line_color=COLORS["muted"], line_width=1)
        fig_chase.update_xaxes(title="Season", dtick=2)
        fig_chase.update_yaxes(title="Chase Win Rate (%)", range=[0, 82])
        apply_plotly_theme(fig_chase, height=340, title="Chasing Success Rate by Season")
        st.plotly_chart(fig_chase, use_container_width=True, config={"displayModeBar": False})

    # Over-by-Over Run Rate & Phase Comparison
    c3, c4 = st.columns([1.35, 1])
    with c3:
        inn1_o = overs[overs["Innings"] == 1].sort_values("Over")
        inn2_o = overs[overs["Innings"] == 2].sort_values("Over")
        fig_over = go.Figure()
        fig_over.add_trace(
            go.Scatter(
                x=inn1_o["Over"],
                y=inn1_o["run_rate"],
                name="1st Innings",
                mode="lines+markers",
                line=dict(color=COLORS["gold"], width=2.5),
                marker=dict(size=6),
                fill="tozeroy",
                fillcolor="rgba(245, 196, 81, 0.08)",
            )
        )
        fig_over.add_trace(
            go.Scatter(
                x=inn2_o["Over"],
                y=inn2_o["run_rate"],
                name="2nd Innings",
                mode="lines+markers",
                line=dict(color=COLORS["teal"], width=2.5),
                marker=dict(size=6),
                fill="tozeroy",
                fillcolor="rgba(20, 184, 166, 0.08)",
            )
        )
        fig_over.update_xaxes(title="Over Number", dtick=1)
        fig_over.update_yaxes(title="Scoring Rate (Runs / Over)")
        apply_plotly_theme(fig_over, height=330, title="Over-by-Over Run Rate Progression")
        st.plotly_chart(fig_over, use_container_width=True, config={"displayModeBar": False})

    with c4:
        phase_order = ["Powerplay (1-6)", "Middle (7-15)", "Death (16-20)"]
        pmap = {p["Phase"]: p for p in stats["phase_stats"]}
        p_rr = [pmap[p]["run_rate"] for p in phase_order if p in pmap]
        p_bpw = [pmap[p]["balls_per_wicket"] for p in phase_order if p in pmap]
        fig_phase = go.Figure()
        fig_phase.add_trace(
            go.Bar(
                x=phase_order,
                y=p_rr,
                name="Run Rate",
                marker_color=[COLORS["info"], COLORS["teal"], COLORS["gold"]],
                text=[f"{v:.2f} RPO" for v in p_rr],
                textposition="outside",
                textfont=dict(color=COLORS["text"], size=11),
            )
        )
        fig_phase.update_yaxes(title="Runs per Over", range=[0, max(p_rr) * 1.25])
        apply_plotly_theme(fig_phase, height=330, title="Scoring Rate by Innings Phase")
        st.plotly_chart(fig_phase, use_container_width=True, config={"displayModeBar": False})

    # Strategic Insights Row (derived directly from real dataset stats)
    render_section_heading("Key Strategic Insights (2008–2023)")
    peak_season = seasons.loc[seasons["avg_inn1_score"].idxmax()]
    high_chase_season = seasons.loc[seasons["chase_win_pct"].idxmax()]
    death_rr = pmap["Death (16-20)"]["run_rate"]
    pp_rr = pmap["Powerplay (1-6)"]["run_rate"]
    mid_rr = pmap["Middle (7-15)"]["run_rate"]
    top_venue_name, top_venue_cnt = next(iter(stats["top_venues"].items()))

    i1, i2, i3 = st.columns(3)
    with i1:
        render_insight_card(
            "Chasing Holds a Measured Edge",
            f"Teams batting second won {stats['chase_wins']} of {stats['total_matches']} completed matches "
            f"({stats['chase_win_pct']:.1f}%). Peak chasing season: {int(high_chase_season['Season'])} "
            f"at {high_chase_season['chase_win_pct']:.1f}% chase wins.",
            "teal",
        )
    with i2:
        render_insight_card(
            "Death-Overs Acceleration",
            f"Scoring accelerates sharply from {pp_rr:.2f} RPO in the Powerplay and {mid_rr:.2f} RPO in "
            f"middle overs to {death_rr:.2f} RPO in overs 16–20 — a {(death_rr - mid_rr):.2f} RPO surge.",
            "gold",
        )
    with i3:
        render_insight_card(
            "Highest-Scoring Era & Venue Volume",
            f"{int(peak_season['Season'])} posted the highest average 1st-innings total "
            f"({peak_season['avg_inn1_score']:.1f} runs). {top_venue_name} leads with {top_venue_cnt} matches "
            f"across {stats['venues_count']} total venues.",
            "teal",
        )

    # Compact recent match log preview
    render_section_heading("Recent Matches Sample")
    recent = matches.sort_values("Date", ascending=False).head(8)[
        ["Date", "Venue", "Bat First", "inn1_runs", "Bat Second", "inn2_runs", "Winner", "win_margin", "win_margin_type"]
    ].copy()
    recent["Date"] = recent["Date"].dt.strftime("%Y-%m-%d")
    recent["Margin"] = recent["win_margin"].astype(int).astype(str) + " " + recent["win_margin_type"]
    recent = recent.rename(
        columns={
            "Bat First": "1st Inn Team",
            "inn1_runs": "1st Inn",
            "Bat Second": "2nd Inn Team",
            "inn2_runs": "2nd Inn",
        }
    )[["Date", "Venue", "1st Inn Team", "1st Inn", "2nd Inn Team", "2nd Inn", "Winner", "Margin"]]
    st.dataframe(recent, use_container_width=True, hide_index=True)

