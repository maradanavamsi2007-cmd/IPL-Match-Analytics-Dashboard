"""Page 4: Flagship Match Simulator — broadcast scoreboard, ML win probability, what-if controls, LR explanations."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import ACTIVE_IPL_TEAMS, COLORS
from src.data_loader import load_models, load_summary_stats
from src.simulator import (
    MatchState,
    apply_event,
    explain_with_logistic_regression,
    predict_win_probability,
)
from src.ui_components import (
    apply_plotly_theme,
    render_page_header,
    render_section_heading,
    team_short,
)

PRESETS = {
    "Custom Scenario": None,
    "Death-Over Thriller (36 off 18, 5 wkts)": ("Chennai Super Kings", "Mumbai Indians", "Wankhede Stadium", 185, 149, 5, 102),
    "Final Over Drama (12 off 6, 4 wkts)": ("Royal Challengers Bangalore", "Kolkata Knight Riders", "M Chinnaswamy Stadium", 192, 180, 6, 114),
    "Last Wicket Edge (10 off 12, 9 down)": ("Rajasthan Royals", "Sunrisers Hyderabad", "Eden Gardens", 168, 158, 9, 108),
    "Steady Powerplay Chase (130 off 84, 1 down)": ("Gujarat Titans", "Delhi Capitals", "Narendra Modi Stadium, Ahmedabad", 176, 46, 1, 36),
    "Mid-Innings Balance (85 off 54, 3 down)": ("Mumbai Indians", "Punjab Kings", "Wankhede Stadium", 180, 95, 3, 66),
}


def _init_sim_state(teams: list[str], venues: list[str]) -> None:
    if "sim_state" not in st.session_state:
        default_venue = "Wankhede Stadium" if "Wankhede Stadium" in venues else venues[0]
        default_bat = "Chennai Super Kings" if "Chennai Super Kings" in teams else teams[0]
        default_bowl = "Mumbai Indians" if "Mumbai Indians" in teams else teams[1]
        st.session_state["sim_state"] = MatchState(
            batting_team=default_bat,
            bowling_team=default_bowl,
            venue=default_venue,
            target=185,
            runs=149,
            wickets=5,
            balls_bowled=102,
            history=[],
        )
        st.session_state["sim_base"] = MatchState(
            batting_team=default_bat,
            bowling_team=default_bowl,
            venue=default_venue,
            target=185,
            runs=149,
            wickets=5,
            balls_bowled=102,
            history=[],
        )
        st.session_state["sim_prob_trace"] = []


def _reset_to(state: MatchState) -> None:
    fresh = MatchState(
        batting_team=state.batting_team,
        bowling_team=state.bowling_team,
        venue=state.venue,
        target=state.target,
        runs=state.runs,
        wickets=state.wickets,
        balls_bowled=state.balls_bowled,
        history=[],
    )
    st.session_state["sim_state"] = fresh
    st.session_state["sim_base"] = MatchState(
        batting_team=fresh.batting_team,
        bowling_team=fresh.bowling_team,
        venue=fresh.venue,
        target=fresh.target,
        runs=fresh.runs,
        wickets=fresh.wickets,
        balls_bowled=fresh.balls_bowled,
        history=[],
    )
    st.session_state["sim_prob_trace"] = []


def render() -> None:
    stats = load_summary_stats()
    models = load_models()
    meta = models["meta"]
    deployed_model = models["deployed"]
    lr_model = models["logistic_regression"]
    rf_model = models["random_forest"]

    teams = sorted(stats["teams"])
    venues = stats["venues"]
    _init_sim_state(teams, venues)

    render_page_header(
        eyebrow="Signature Interactive Engine",
        title="Match Simulator",
        subtitle="Second-innings real-time win probability estimation with interactive ball-by-ball what-if analysis.",
        badge_label="Deployed Model",
        badge_value=meta["selected_name"],
    )

    # Scenario configuration panel
    with st.expander("Configure Match Scenario or Load Preset", expanded=False):
        p_col, _ = st.columns([2, 1])
        with p_col:
            preset_choice = st.selectbox("Quick Presentation Preset", list(PRESETS.keys()), index=1)
        if preset_choice != "Custom Scenario" and PRESETS[preset_choice] is not None:
            if st.button("Load Selected Preset", use_container_width=False):
                bt, bw, vn, tgt, rn, wk, bl = PRESETS[preset_choice]
                vn = vn if vn in venues else venues[0]
                _reset_to(MatchState(bt, bw, vn, tgt, rn, wk, bl))
                st.rerun()

        base: MatchState = st.session_state["sim_base"]
        c1, c2, c3 = st.columns(3)
        with c1:
            bat_idx = teams.index(base.batting_team) if base.batting_team in teams else 0
            new_bat = st.selectbox("Batting Team (Chasing)", teams, index=bat_idx, key="sim_cfg_bat")
        with c2:
            bowl_idx = teams.index(base.bowling_team) if base.bowling_team in teams else 1
            new_bowl = st.selectbox("Bowling Team (Defending)", teams, index=bowl_idx, key="sim_cfg_bowl")
        with c3:
            ven_idx = venues.index(base.venue) if base.venue in venues else 0
            new_ven = st.selectbox("Venue", venues, index=ven_idx, key="sim_cfg_ven")

        c4, c5, c6, c7 = st.columns(4)
        with c4:
            new_target = st.number_input("Target Score", min_value=1, max_value=350, value=int(base.target), step=1, key="sim_cfg_tgt")
        with c5:
            new_runs = st.number_input("Current Score", min_value=0, max_value=350, value=int(base.runs), step=1, key="sim_cfg_runs")
        with c6:
            new_wkts = st.number_input("Wickets Lost", min_value=0, max_value=10, value=int(base.wickets), step=1, key="sim_cfg_wkts")
        with c7:
            new_balls = st.number_input("Legal Balls Completed", min_value=0, max_value=120, value=int(base.balls_bowled), step=1, key="sim_cfg_balls")

        if st.button("Apply Custom Scenario", type="primary"):
            cand = MatchState(new_bat, new_bowl, new_ven, int(new_target), int(new_runs), int(new_wkts), int(new_balls))
            valid, msg = cand.validate()
            if not valid:
                st.error(msg)
            else:
                _reset_to(cand)
                st.rerun()

    # Model prediction source selector
    state: MatchState = st.session_state["sim_state"]
    valid, err_msg = state.validate()
    if not valid:
        st.error(err_msg)
        return

    prob_dep, is_terminal = predict_win_probability(state, deployed_model)
    prob_lr, _ = predict_win_probability(state, lr_model)
    prob_rf, _ = predict_win_probability(state, rf_model)

    # Record initial baseline point in trace
    if len(st.session_state["sim_prob_trace"]) == 0:
        st.session_state["sim_prob_trace"].append(
            {
                "label": f"Start ({state.overs_str})",
                "prob_pct": prob_dep * 100.0,
                "event": "Start",
            }
        )

    bat_pct = prob_dep * 100.0
    bowl_pct = (1.0 - prob_dep) * 100.0
    rrr_display = "—" if state.required_run_rate is None else f"{state.required_run_rate:.2f}"
    crr_display = f"{state.current_run_rate:.2f}"
    badge_cls = "sb-badge" if state.status == "LIVE" else "sb-badge ended"
    badge_txt = "LIVE CHASE" if state.status == "LIVE" else state.status.replace("_", " ")

    # Broadcast Scoreboard
    st.markdown(
        f"""
        <div class="scoreboard">
            <div class="sb-top">
                <span class="{badge_cls}">{badge_txt}</span>
                <span class="sb-venue">{state.venue} · 2nd Innings</span>
            </div>
            <div class="sb-main">
                <div>
                    <div class="sb-team-role">Chasing · Batting</div>
                    <div class="sb-team-name">{state.batting_team} ({team_short(state.batting_team)})</div>
                    <div class="sb-score">{state.runs}/{state.wickets}<span class="sb-overs">({state.overs_str} ov)</span></div>
                </div>
                <div class="sb-center">
                    <div class="sb-target-label">Target</div>
                    <div class="sb-target-val">{state.target}</div>
                </div>
                <div style="text-align:right;">
                    <div class="sb-team-role">Defending · Bowling</div>
                    <div class="sb-team-name">{state.bowling_team} ({team_short(state.bowling_team)})</div>
                    <div style="font-size:1.3rem;font-weight:700;color:{COLORS['muted']};margin-top:8px;">
                        1st Inn: {state.target - 1}
                    </div>
                </div>
            </div>
            <div class="sb-strip">
                <div class="sb-stat"><div class="sb-stat-label">Runs Required</div><div class="sb-stat-val">{state.runs_required}</div></div>
                <div class="sb-stat"><div class="sb-stat-label">Balls Remaining</div><div class="sb-stat-val">{state.balls_remaining}</div></div>
                <div class="sb-stat"><div class="sb-stat-label">Wickets in Hand</div><div class="sb-stat-val">{state.wickets_remaining}</div></div>
                <div class="sb-stat"><div class="sb-stat-label">Current RR</div><div class="sb-stat-val">{crr_display}</div></div>
                <div class="sb-stat"><div class="sb-stat-label">Required RR</div><div class="sb-stat-val">{rrr_display}</div></div>
            </div>
            <div class="sb-status-line">{state.status_message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Prominent Win Probability Comparison Bar + side-by-side model readout
    st.markdown(
        f"""
        <div class="prob-card">
            <div class="prob-header">
                <div>
                    <div class="prob-team">{team_short(state.batting_team)} Win Probability</div>
                    <div class="prob-pct" style="color:{COLORS['teal']};">{bat_pct:.1f}%</div>
                </div>
                <div style="text-align:center;">
                    <div style="font-size:0.70rem;text-transform:uppercase;letter-spacing:0.08em;color:{COLORS['muted']};font-weight:700;">
                        {"Deterministic Match Result" if is_terminal else f"Model: {meta['selected_name']}"}
                    </div>
                    <div style="font-size:0.78rem;color:{COLORS['muted']};margin-top:4px;">
                        LR: <strong style="color:{COLORS['text']};">{prob_lr*100:.1f}%</strong>
                        &nbsp;·&nbsp;
                        RF: <strong style="color:{COLORS['text']};">{prob_rf*100:.1f}%</strong>
                    </div>
                </div>
                <div style="text-align:right;">
                    <div class="prob-team">{team_short(state.bowling_team)} Win Probability</div>
                    <div class="prob-pct" style="color:{COLORS['gold']};">{bowl_pct:.1f}%</div>
                </div>
            </div>
            <div class="prob-bar-track">
                <div class="prob-bar-left" style="width:{bat_pct:.2f}%;"></div>
                <div class="prob-bar-right" style="width:{bowl_pct:.2f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # What-If Event Controls (strictly ordered per spec)
    render_section_heading("What-If Next Legal Delivery Controls")
    is_live = state.status == "LIVE"
    b1, b2, b3, b4, b5, b6 = st.columns(6)

    def _trigger(ev: str) -> None:
        nxt = apply_event(state, ev)
        st.session_state["sim_state"] = nxt
        np_prob, _ = predict_win_probability(nxt, deployed_model)
        label_map = {"dot": "0", "+1": "1", "+4": "4", "+6": "6", "wicket": "W"}
        st.session_state["sim_prob_trace"].append(
            {
                "label": f"{nxt.overs_str} ({label_map[ev]})",
                "prob_pct": np_prob * 100.0,
                "event": label_map[ev],
            }
        )
        st.rerun()

    with b1:
        if st.button("Dot Ball", disabled=not is_live, use_container_width=True, key="btn_dot"):
            _trigger("dot")
    with b2:
        if st.button("+1 Run", disabled=not is_live, use_container_width=True, key="btn_1"):
            _trigger("+1")
    with b3:
        if st.button("+4 Runs", disabled=not is_live, use_container_width=True, key="btn_4"):
            _trigger("+4")
    with b4:
        if st.button("+6 Runs", disabled=not is_live, use_container_width=True, key="btn_6"):
            _trigger("+6")
    with b5:
        if st.button("Wicket", disabled=not is_live, use_container_width=True, key="btn_wkt"):
            _trigger("wicket")
    with b6:
        if st.button("Reset", use_container_width=True, type="primary", key="btn_reset"):
            _reset_to(st.session_state["sim_base"])
            st.rerun()

    # Recent delivery pills strip
    if len(state.history) > 0:
        pills = []
        for h in state.history[-18:]:
            ev = h["event"]
            cls = "ball-pill"
            if ev == "4":
                cls += " four"
            elif ev == "6":
                cls += " six"
            elif ev == "W":
                cls += " wicket"
            pills.append(f'<span class="{cls}" title="Over {h["over"]} — {h["score"]}">{ev}</span>')
        st.markdown(
            f'<div class="ball-strip"><span style="font-size:0.75rem;color:{COLORS["muted"]};font-weight:700;margin-right:6px;">RECENT BALLS:</span>{"".join(pills)}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Bottom row: Probability Trajectory + Logistic Regression Explanation
    left_c, right_c = st.columns([1.05, 1.15])
    with left_c:
        trace = st.session_state["sim_prob_trace"]
        xs = [t["label"] for t in trace]
        ys = [t["prob_pct"] for t in trace]
        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=f"{team_short(state.batting_team)} Win %",
                line=dict(color=COLORS["teal"], width=2.8),
                marker=dict(size=8, color=COLORS["gold"], line=dict(color=COLORS["bg"], width=1)),
                fill="tozeroy",
                fillcolor="rgba(20, 184, 166, 0.12)",
            )
        )
        fig_tr.add_hline(y=50, line_dash="dash", line_color=COLORS["muted"], line_width=1)
        fig_tr.update_yaxes(title=f"{team_short(state.batting_team)} Win Probability (%)", range=[0, 102])
        fig_tr.update_xaxes(title="Simulated Delivery Sequence")
        apply_plotly_theme(fig_tr, height=340, title="Live Win Probability Shift")
        st.plotly_chart(fig_tr, use_container_width=True, config={"displayModeBar": False})

    with right_c:
        if is_terminal:
            st.info(
                f"Match has concluded ({state.status_message}). Exact cricket rules determine the 100% / 0% / 50% result; "
                "click **Reset** to simulate further deliveries."
            )
        else:
            contribs = explain_with_logistic_regression(state, lr_model)[:8]
            contribs_rev = list(reversed(contribs))
            factors = [c["factor"] for c in contribs_rev]
            vals = [c["contribution"] for c in contribs_rev]
            bar_cols = [COLORS["teal"] if v >= 0 else COLORS["gold"] for v in vals]

            fig_exp = go.Figure(
                go.Bar(
                    y=factors,
                    x=vals,
                    orientation="h",
                    marker_color=bar_cols,
                    text=[f"{v:+.2f}" for v in vals],
                    textposition="outside",
                    textfont=dict(size=10, color=COLORS["text"]),
                )
            )
            fig_exp.add_vline(x=0, line_color=COLORS["muted"], line_width=1)
            max_abs = max(abs(v) for v in vals) if vals else 1.0
            fig_exp.update_xaxes(
                title="Log-Odds Contribution (Teal = Helps Chase, Gold = Helps Bowling)",
                range=[-max_abs * 1.32, max_abs * 1.32],
            )
            apply_plotly_theme(fig_exp, height=340, title="Prediction Drivers — Logistic Regression (Log-Odds)")
            st.plotly_chart(fig_exp, use_container_width=True, config={"displayModeBar": False})

    # Plain-English explanation footer
    if not is_terminal:
        top_help = [c for c in explain_with_logistic_regression(state, lr_model) if c["contribution"] > 0][:2]
        top_hurt = [c for c in explain_with_logistic_regression(state, lr_model) if c["contribution"] < 0][:2]
        help_txt = ", ".join(c["factor"] for c in top_help) if top_help else "none significantly"
        hurt_txt = ", ".join(c["factor"] for c in top_hurt) if top_hurt else "none significantly"
        st.caption(
            f"**How to read this explanation (Logistic Regression model):** Each bar shows how much a feature shifts the log-odds "
            f"of {state.batting_team} winning the chase relative to an average historical match state. "
            f"Currently strongest factors **favoring the chase**: {help_txt}. Strongest factors **favoring the bowling side**: {hurt_txt}. "
            f"Note: Logistic Regression yields exact additive linear contributions; Random Forest probability ({prob_rf*100:.1f}%) is shown for side-by-side comparison."
        )

