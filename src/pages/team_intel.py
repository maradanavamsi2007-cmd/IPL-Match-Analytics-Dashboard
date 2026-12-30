"""Page 2: Team Intelligence — franchise performance, venue impact, and head-to-head comparison."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import ACTIVE_IPL_TEAMS, COLORS
from src.data_loader import load_matches
from src.ui_components import (
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
    render_section_heading,
    team_color,
    team_short,
)


def _compute_team_table(matches: pd.DataFrame) -> pd.DataFrame:
    teams = sorted(set(matches["Bat First"]).union(set(matches["Bat Second"])))
    rows = []
    for t in teams:
        tm = matches[(matches["Bat First"] == t) | (matches["Bat Second"] == t)]
        played = len(tm)
        wins = int((tm["Winner"] == t).sum())
        bat1 = tm[tm["Bat First"] == t]
        bat2 = tm[tm["Bat Second"] == t]
        rows.append(
            {
                "Team": t,
                "Matches": played,
                "Wins": wins,
                "Losses": played - wins,
                "Win %": (wins * 100.0 / played) if played else 0.0,
                "Defend Win %": (int((bat1["Winner"] == t).sum()) * 100.0 / len(bat1)) if len(bat1) else 0.0,
                "Chase Win %": (int((bat2["Winner"] == t).sum()) * 100.0 / len(bat2)) if len(bat2) else 0.0,
                "Avg 1st Inn": float(bat1["inn1_runs"].mean()) if len(bat1) else 0.0,
                "Avg 2nd Inn": float(bat2["inn2_runs"].mean()) if len(bat2) else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(["Wins", "Win %"], ascending=[False, False]).reset_index(drop=True)


def render() -> None:
    matches = load_matches()
    seasons = sorted(matches["Season"].unique().tolist())

    render_page_header(
        eyebrow="Franchise Analytics",
        title="Team Intelligence",
        subtitle="Historical win efficiency, chasing vs defending profiles, and head-to-head matchup intelligence.",
        badge_label="Franchises",
        badge_value=f"{len(set(matches['Bat First']).union(set(matches['Bat Second'])))} teams (renames unified)",
    )

    f1, f2 = st.columns([1.2, 2.2])
    with f1:
        yr_range = st.slider("Season Range", int(min(seasons)), int(max(seasons)), (int(min(seasons)), int(max(seasons))))
    filtered = matches[(matches["Season"] >= yr_range[0]) & (matches["Season"] <= yr_range[1])]
    team_df = _compute_team_table(filtered)
    with f2:
        st.caption(
            f"Showing **{len(filtered):,}** matches ({yr_range[0]}–{yr_range[1]}). "
            "Historical renames unified: DD → DC, KXIP → PBKS, RPSs → RPS."
        )

    # Top KPI summary for active range
    if len(team_df) > 0:
        most_wins = team_df.iloc[0]
        best_pct = team_df[team_df["Matches"] >= 15].sort_values("Win %", ascending=False)
        best_pct_row = best_pct.iloc[0] if len(best_pct) else most_wins
        best_chase = team_df[team_df["Matches"] >= 15].sort_values("Chase Win %", ascending=False)
        best_chase_row = best_chase.iloc[0] if len(best_chase) else most_wins
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Most Wins", f"{most_wins['Wins']}", most_wins["Team"], "teal")
        with k2:
            render_kpi_card("Best Win Rate (≥15M)", f"{best_pct_row['Win %']:.1f}%", best_pct_row["Team"], "gold")
        with k3:
            render_kpi_card("Top Chasing Team", f"{best_chase_row['Chase Win %']:.1f}%", best_chase_row["Team"], "teal")
        with k4:
            render_kpi_card("Matches in Filter", f"{len(filtered):,}", f"{yr_range[0]}–{yr_range[1]}", "neutral")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        top_t = team_df.sort_values("Win %", ascending=True)
        fig_wr = go.Figure(
            go.Bar(
                y=[team_short(t) for t in top_t["Team"]],
                x=top_t["Win %"],
                orientation="h",
                marker_color=[team_color(t) for t in top_t["Team"]],
                text=[f"{w:.1f}% ({m}M)" for w, m in zip(top_t["Win %"], top_t["Matches"])],
                textposition="outside",
                textfont=dict(size=10, color=COLORS["text"]),
                hovertext=top_t["Team"],
            )
        )
        fig_wr.update_xaxes(title="Win Percentage (%)", range=[0, 82])
        fig_wr.update_yaxes(title="")
        apply_plotly_theme(fig_wr, height=390, title="Franchise Win Percentage")
        st.plotly_chart(fig_wr, use_container_width=True, config={"displayModeBar": False})

    with c2:
        main_t = team_df[team_df["Team"].isin(ACTIVE_IPL_TEAMS)].sort_values("Chase Win %", ascending=False)
        if len(main_t) == 0:
            main_t = team_df.head(10)
        fig_cd = go.Figure()
        fig_cd.add_trace(
            go.Bar(
                name="Chasing Win %",
                x=[team_short(t) for t in main_t["Team"]],
                y=main_t["Chase Win %"],
                marker_color=COLORS["teal"],
            )
        )
        fig_cd.add_trace(
            go.Bar(
                name="Defending Win %",
                x=[team_short(t) for t in main_t["Team"]],
                y=main_t["Defend Win %"],
                marker_color=COLORS["gold"],
            )
        )
        fig_cd.update_layout(barmode="group")
        fig_cd.update_yaxes(title="Win Rate (%)", range=[0, 90])
        apply_plotly_theme(fig_cd, height=390, title="Chasing vs Defending Win Rate")
        st.plotly_chart(fig_cd, use_container_width=True, config={"displayModeBar": False})

    # Head-to-Head Comparison
    render_section_heading("Head-to-Head Matchup Comparison")
    available_teams = team_df["Team"].tolist()
    default_a = available_teams.index("Chennai Super Kings") if "Chennai Super Kings" in available_teams else 0
    default_b = available_teams.index("Mumbai Indians") if "Mumbai Indians" in available_teams else min(1, len(available_teams) - 1)

    s1, s2 = st.columns(2)
    with s1:
        team_a = st.selectbox("Select Team A", available_teams, index=default_a, key="h2h_a")
    with s2:
        team_b = st.selectbox("Select Team B", available_teams, index=default_b, key="h2h_b")

    if team_a == team_b:
        st.warning("Select two different franchises to run a head-to-head comparison.")
    else:
        h2h = filtered[
            ((filtered["Bat First"] == team_a) & (filtered["Bat Second"] == team_b))
            | ((filtered["Bat First"] == team_b) & (filtered["Bat Second"] == team_a))
        ].sort_values("Date", ascending=False)
        wins_a = int((h2h["Winner"] == team_a).sum())
        wins_b = int((h2h["Winner"] == team_b).sum())
        total_h2h = len(h2h)
        pct_a = (wins_a * 100.0 / total_h2h) if total_h2h else 50.0
        pct_b = 100.0 - pct_a if total_h2h else 50.0
        col_a, col_b = team_color(team_a), team_color(team_b)

        row_a = team_df[team_df["Team"] == team_a].iloc[0]
        row_b = team_df[team_df["Team"] == team_b].iloc[0]

        left_card, mid_card, right_card = st.columns([1.2, 1.0, 1.2])
        with left_card:
            st.markdown(
                f"""
                <div class="compare-card" style="border-top:3px solid {col_a};">
                    <div class="compare-name">{team_a}</div>
                    <div class="compare-sub">Head-to-Head Wins: {wins_a} of {total_h2h}</div>
                    <div class="compare-grid">
                        <div class="compare-stat"><div class="compare-stat-lbl">Overall Win %</div><div class="compare-stat-val">{row_a['Win %']:.1f}%</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">Chase %</div><div class="compare-stat-val">{row_a['Chase Win %']:.1f}%</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">Avg 1st Inn</div><div class="compare-stat-val">{row_a['Avg 1st Inn']:.1f}</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with mid_card:
            st.markdown(
                f"""
                <div class="compare-card" style="text-align:center;">
                    <div class="kpi-label">Rivalry Split ({total_h2h} Matches)</div>
                    <div style="font-size:1.85rem;font-weight:800;margin:6px 0;font-variant-numeric:tabular-nums;">
                        <span style="color:{col_a};">{wins_a}</span>
                        <span style="color:{COLORS['muted']};font-size:1.1rem;margin:0 8px;">vs</span>
                        <span style="color:{col_b};">{wins_b}</span>
                    </div>
                    <div style="height:12px;border-radius:6px;overflow:hidden;display:flex;background:{COLORS['elevated']};margin-top:8px;">
                        <div style="width:{pct_a:.1f}%;background:{col_a};"></div>
                        <div style="width:{pct_b:.1f}%;background:{col_b};"></div>
                    </div>
                    <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:{COLORS['muted']};margin-top:5px;">
                        <span>{team_short(team_a)} {pct_a:.1f}%</span>
                        <span>{team_short(team_b)} {pct_b:.1f}%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right_card:
            st.markdown(
                f"""
                <div class="compare-card" style="border-top:3px solid {col_b};">
                    <div class="compare-name">{team_b}</div>
                    <div class="compare-sub">Head-to-Head Wins: {wins_b} of {total_h2h}</div>
                    <div class="compare-grid">
                        <div class="compare-stat"><div class="compare-stat-lbl">Overall Win %</div><div class="compare-stat-val">{row_b['Win %']:.1f}%</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">Chase %</div><div class="compare-stat-val">{row_b['Chase Win %']:.1f}%</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">Avg 1st Inn</div><div class="compare-stat-val">{row_b['Avg 1st Inn']:.1f}</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if total_h2h > 0:
            h2h_season = (
                h2h.assign(a_win=(h2h["Winner"] == team_a).astype(int), b_win=(h2h["Winner"] == team_b).astype(int))
                .groupby("Season", as_index=False)[["a_win", "b_win"]]
                .sum()
            )
            fig_h2h = go.Figure()
            fig_h2h.add_trace(go.Bar(x=h2h_season["Season"], y=h2h_season["a_win"], name=team_short(team_a), marker_color=col_a))
            fig_h2h.add_trace(go.Bar(x=h2h_season["Season"], y=h2h_season["b_win"], name=team_short(team_b), marker_color=col_b))
            fig_h2h.update_layout(barmode="stack")
            fig_h2h.update_xaxes(title="Season", dtick=1)
            fig_h2h.update_yaxes(title="Wins", dtick=1)
            apply_plotly_theme(fig_h2h, height=280, title=f"Season-by-Season Rivalry: {team_short(team_a)} vs {team_short(team_b)}")
            st.plotly_chart(fig_h2h, use_container_width=True, config={"displayModeBar": False})

    render_section_heading("Complete Franchise Summary Table")
    display_df = team_df.copy()
    for col in ["Win %", "Defend Win %", "Chase Win %", "Avg 1st Inn", "Avg 2nd Inn"]:
        display_df[col] = display_df[col].round(1)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

