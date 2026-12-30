"""Page 3: Player Intelligence — batting, bowling, and side-by-side scouting comparison."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS
from src.data_loader import load_batting_stats, load_bowling_stats
from src.ui_components import (
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
    render_section_heading,
    team_color,
)


def render() -> None:
    bat = load_batting_stats()
    bowl = load_bowling_stats()

    render_page_header(
        eyebrow="Scouting & Player Analytics",
        title="Player Intelligence",
        subtitle="Career batting and bowling efficiency, consistency vs impact quadrants, and side-by-side scouting profiles.",
        badge_label="Player Pool",
        badge_value=f"{len(bat):,} batters · {len(bowl):,} bowlers",
    )

    tab_bat, tab_bowl, tab_cmp = st.tabs(["Batting Leaderboard", "Bowling Leaderboard", "Head-to-Head Scouting"])

    # ---------------- BATTING TAB ----------------
    with tab_bat:
        f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
        with f1:
            min_runs = st.slider("Minimum Career Runs", 100, 3000, 1000, step=100, key="bat_min_runs")
        with f2:
            min_balls = st.slider("Minimum Balls Faced", 50, 2000, 500, step=50, key="bat_min_balls")
        with f3:
            bat_teams = ["All Teams"] + sorted(bat["team"].dropna().unique().tolist())
            sel_team = st.selectbox("Primary Franchise", bat_teams, key="bat_team_filter")

        bf = bat[(bat["runs"] >= min_runs) & (bat["balls_faced"] >= min_balls)].copy()
        if sel_team != "All Teams":
            bf = bf[bf["team"] == sel_team]

        if len(bf) == 0:
            st.info("No batters match the selected filter thresholds. Lower the minimum runs or balls.")
        else:
            top_r = bf.sort_values("runs", ascending=False).iloc[0]
            top_sr = bf.sort_values("strike_rate", ascending=False).iloc[0]
            top_avg = bf.sort_values("average", ascending=False).iloc[0]
            top_six = bf.sort_values("sixes", ascending=False).iloc[0]

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Leading Run Scorer", f"{int(top_r['runs']):,}", f"{top_r['player']} ({int(top_r['innings'])} inn)", "teal")
            with k2:
                render_kpi_card("Highest Strike Rate", f"{top_sr['strike_rate']:.1f}", f"{top_sr['player']} ({int(top_sr['runs']):,} runs)", "gold")
            with k3:
                render_kpi_card("Best Batting Average", f"{top_avg['average']:.1f}", f"{top_avg['player']} ({int(top_avg['fifties'])}×50, {int(top_avg['hundreds'])}×100)", "teal")
            with k4:
                render_kpi_card("Most Sixes", f"{int(top_six['sixes']):,}", f"{top_six['player']}", "gold")

            c1, c2 = st.columns([1.15, 1.15])
            with c1:
                top12 = bf.sort_values("runs", ascending=False).head(12).sort_values("runs", ascending=True)
                fig_top = go.Figure(
                    go.Bar(
                        y=top12["player"],
                        x=top12["runs"],
                        orientation="h",
                        marker_color=[team_color(t) for t in top12["team"]],
                        text=[f"{int(r):,}" for r in top12["runs"]],
                        textposition="outside",
                        textfont=dict(size=10, color=COLORS["text"]),
                    )
                )
                fig_top.update_xaxes(title="Career Runs", range=[0, top12["runs"].max() * 1.18])
                apply_plotly_theme(fig_top, height=370, title="Top 12 Run Scorers (Filtered)")
                st.plotly_chart(fig_top, use_container_width=True, config={"displayModeBar": False})

            with c2:
                scat = bf.head(80)
                fig_sc = go.Figure(
                    go.Scatter(
                        x=scat["average"],
                        y=scat["strike_rate"],
                        mode="markers",
                        text=scat["player"],
                        customdata=scat[["runs", "boundary_pct", "team"]].values,
                        marker=dict(
                            size=scat["runs"] / scat["runs"].max() * 26 + 7,
                            color=scat["boundary_pct"],
                            colorscale=[[0, COLORS["info"]], [0.5, COLORS["teal"]], [1, COLORS["gold"]]],
                            colorbar=dict(title="Boundary %", tickfont=dict(color=COLORS["muted"])),
                            line=dict(color=COLORS["bg"], width=1),
                            opacity=0.88,
                        ),
                        hovertemplate="<b>%{text}</b><br>Avg: %{x:.1f} | SR: %{y:.1f}<br>Runs: %{customdata[0]:,}<br>Boundary %: %{customdata[1]:.1f}%<extra></extra>",
                    )
                )
                fig_sc.add_vline(x=float(scat["average"].median()), line_dash="dash", line_color=COLORS["border"], line_width=1)
                fig_sc.add_hline(y=float(scat["strike_rate"].median()), line_dash="dash", line_color=COLORS["border"], line_width=1)
                fig_sc.update_xaxes(title="Batting Average")
                fig_sc.update_yaxes(title="Strike Rate")
                apply_plotly_theme(fig_sc, height=370, title="Consistency vs Impact (Avg × Strike Rate)")
                st.plotly_chart(fig_sc, use_container_width=True, config={"displayModeBar": False})

            tbl = bf[["player", "team", "innings", "runs", "average", "strike_rate", "fours", "sixes", "fifties", "hundreds", "high_score", "boundary_pct"]].copy()
            for col in ["average", "strike_rate", "boundary_pct"]:
                tbl[col] = tbl[col].round(1)
            tbl.columns = ["Batter", "Primary Team", "Innings", "Runs", "Average", "Strike Rate", "4s", "6s", "50s", "100s", "HS", "Boundary %"]
            st.dataframe(tbl.head(50), use_container_width=True, hide_index=True)

    # ---------------- BOWLING TAB ----------------
    with tab_bowl:
        f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
        with f1:
            min_wkts = st.slider("Minimum Career Wickets", 10, 120, 40, step=5, key="bowl_min_wkts")
        with f2:
            min_overs = st.slider("Minimum Overs Bowled", 20, 300, 80, step=10, key="bowl_min_overs")
        with f3:
            bowl_teams = ["All Teams"] + sorted(bowl["team"].dropna().unique().tolist())
            sel_bteam = st.selectbox("Primary Franchise", bowl_teams, key="bowl_team_filter")

        bw = bowl[(bowl["wickets"] >= min_wkts) & (bowl["overs"] >= min_overs)].copy()
        if sel_bteam != "All Teams":
            bw = bw[bw["team"] == sel_bteam]

        if len(bw) == 0:
            st.info("No bowlers match the selected filter thresholds. Lower the minimum wickets or overs.")
        else:
            top_w = bw.sort_values("wickets", ascending=False).iloc[0]
            best_eco = bw.sort_values("economy", ascending=True).iloc[0]
            best_sr = bw.sort_values("strike_rate", ascending=True).iloc[0]
            best_dot = bw.sort_values("dot_pct", ascending=False).iloc[0]

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Leading Wicket Taker", f"{int(top_w['wickets'])}", f"{top_w['player']} (Best {top_w['best_figures']})", "teal")
            with k2:
                render_kpi_card("Best Economy Rate", f"{best_eco['economy']:.2f}", f"{best_eco['player']} ({best_eco['overs']:.0f} ov)", "gold")
            with k3:
                render_kpi_card("Best Bowling SR", f"{best_sr['strike_rate']:.1f}", f"{best_sr['player']} (balls/wkt)", "teal")
            with k4:
                render_kpi_card("Highest Dot Ball %", f"{best_dot['dot_pct']:.1f}%", f"{best_dot['player']}", "gold")

            c1, c2 = st.columns([1.15, 1.15])
            with c1:
                top12b = bw.sort_values("wickets", ascending=False).head(12).sort_values("wickets", ascending=True)
                fig_bw = go.Figure(
                    go.Bar(
                        y=top12b["player"],
                        x=top12b["wickets"],
                        orientation="h",
                        marker_color=[team_color(t) for t in top12b["team"]],
                        text=[f"{int(w)}" for w in top12b["wickets"]],
                        textposition="outside",
                        textfont=dict(size=10, color=COLORS["text"]),
                    )
                )
                fig_bw.update_xaxes(title="Career Wickets", range=[0, top12b["wickets"].max() * 1.18])
                apply_plotly_theme(fig_bw, height=370, title="Top 12 Wicket Takers (Filtered)")
                st.plotly_chart(fig_bw, use_container_width=True, config={"displayModeBar": False})

            with c2:
                bscat = bw.head(80)
                fig_bs = go.Figure(
                    go.Scatter(
                        x=bscat["economy"],
                        y=bscat["strike_rate"],
                        mode="markers",
                        text=bscat["player"],
                        customdata=bscat[["wickets", "dot_pct"]].values,
                        marker=dict(
                            size=bscat["wickets"] / bscat["wickets"].max() * 26 + 7,
                            color=bscat["dot_pct"],
                            colorscale=[[0, COLORS["gold"]], [0.5, COLORS["teal"]], [1, COLORS["info"]]],
                            colorbar=dict(title="Dot %", tickfont=dict(color=COLORS["muted"])),
                            line=dict(color=COLORS["bg"], width=1),
                            opacity=0.88,
                        ),
                        hovertemplate="<b>%{text}</b><br>Econ: %{x:.2f} | SR: %{y:.1f}<br>Wickets: %{customdata[0]}<br>Dot %: %{customdata[1]:.1f}%<extra></extra>",
                    )
                )
                fig_bs.add_vline(x=float(bscat["economy"].median()), line_dash="dash", line_color=COLORS["border"], line_width=1)
                fig_bs.add_hline(y=float(bscat["strike_rate"].median()), line_dash="dash", line_color=COLORS["border"], line_width=1)
                fig_bs.update_xaxes(title="Economy Rate (Lower = Better)")
                fig_bs.update_yaxes(title="Bowling Strike Rate (Lower = Better)")
                apply_plotly_theme(fig_bs, height=370, title="Control vs Penetration (Econ × Strike Rate)")
                st.plotly_chart(fig_bs, use_container_width=True, config={"displayModeBar": False})

            btbl = bw[["player", "team", "matches", "overs", "wickets", "economy", "average", "strike_rate", "dot_pct", "best_figures"]].copy()
            for col in ["overs", "average", "strike_rate", "dot_pct"]:
                btbl[col] = btbl[col].round(1)
            btbl["economy"] = btbl["economy"].round(2)
            btbl.columns = ["Bowler", "Primary Team", "Matches", "Overs", "Wickets", "Economy", "Average", "SR", "Dot %", "Best"]
            st.dataframe(btbl.head(50), use_container_width=True, hide_index=True)

    # ---------------- COMPARISON TAB ----------------
    with tab_cmp:
        render_section_heading("Side-by-Side Batter Scouting Comparison")
        top_bat_names = bat.head(150)["player"].tolist()
        idx_a = top_bat_names.index("V Kohli") if "V Kohli" in top_bat_names else 0
        idx_b = top_bat_names.index("RG Sharma") if "RG Sharma" in top_bat_names else min(1, len(top_bat_names) - 1)
        ca, cb = st.columns(2)
        with ca:
            p1_name = st.selectbox("Batter A", top_bat_names, index=idx_a, key="cmp_p1")
        with cb:
            p2_name = st.selectbox("Batter B", top_bat_names, index=idx_b, key="cmp_p2")

        p1 = bat[bat["player"] == p1_name].iloc[0]
        p2 = bat[bat["player"] == p2_name].iloc[0]

        def _bat_card(p, accent):
            st.markdown(
                f"""
                <div class="compare-card" style="border-top:3px solid {accent};">
                    <div class="compare-name">{p['player']}</div>
                    <div class="compare-sub">{p['team']} · {int(p['innings'])} Innings · {int(p['seasons'])} Seasons</div>
                    <div class="compare-grid">
                        <div class="compare-stat"><div class="compare-stat-lbl">Runs</div><div class="compare-stat-val">{int(p['runs']):,}</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">Average</div><div class="compare-stat-val">{p['average']:.1f}</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">Strike Rate</div><div class="compare-stat-val">{p['strike_rate']:.1f}</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">Fours</div><div class="compare-stat-val">{int(p['fours']):,}</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">Sixes</div><div class="compare-stat-val">{int(p['sixes']):,}</div></div>
                        <div class="compare-stat"><div class="compare-stat-lbl">High Score</div><div class="compare-stat-val">{int(p['high_score'])}</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        cc1, cc2 = st.columns(2)
        with cc1:
            _bat_card(p1, COLORS["teal"])
        with cc2:
            _bat_card(p2, COLORS["gold"])

        # Normalized radar comparison across 5 batting dimensions
        metrics = [
            ("Runs Volume", float(p1["runs"]), float(p2["runs"]), float(bat["runs"].max())),
            ("Average", float(p1["average"]), float(p2["average"]), 50.0),
            ("Strike Rate", float(p1["strike_rate"]), float(p2["strike_rate"]), 180.0),
            ("Boundary %", float(p1["boundary_pct"]), float(p2["boundary_pct"]), 85.0),
            ("Sixes / Inn", float(p1["sixes"] / max(p1["innings"], 1)), float(p2["sixes"] / max(p2["innings"], 1)), 2.5),
        ]
        cats = [m[0] for m in metrics] + [metrics[0][0]]
        v1 = [min(100.0, m[1] / m[3] * 100.0) for m in metrics]
        v1.append(v1[0])
        v2 = [min(100.0, m[2] / m[3] * 100.0) for m in metrics]
        v2.append(v2[0])

        fig_rad = go.Figure()
        fig_rad.add_trace(
            go.Scatterpolar(r=v1, theta=cats, fill="toself", name=p1_name, line=dict(color=COLORS["teal"], width=2), fillcolor="rgba(20,184,166,0.18)")
        )
        fig_rad.add_trace(
            go.Scatterpolar(r=v2, theta=cats, fill="toself", name=p2_name, line=dict(color=COLORS["gold"], width=2), fillcolor="rgba(245,196,81,0.18)")
        )
        fig_rad.update_layout(
            polar=dict(
                bgcolor=COLORS["elevated"],
                radialaxis=dict(visible=True, range=[0, 100], gridcolor=COLORS["border"], tickfont=dict(color=COLORS["muted"], size=9)),
                angularaxis=dict(gridcolor=COLORS["border"], tickfont=dict(color=COLORS["text"], size=11)),
            )
        )
        apply_plotly_theme(fig_rad, height=350, title="Normalized Scouting Radar (0–100 Scale)")
        st.plotly_chart(fig_rad, use_container_width=True, config={"displayModeBar": False})

