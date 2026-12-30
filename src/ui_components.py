"""Premium dark navy sports intelligence UI design system and reusable HTML/Plotly components."""
from __future__ import annotations

import html
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS, TEAM_COLORS, TEAM_SHORT


def inject_css() -> None:
    """Inject restrained, projector-friendly dark navy enterprise styling."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {{
            --bg: {COLORS['bg']};
            --sidebar: {COLORS['sidebar']};
            --card: {COLORS['card']};
            --elevated: {COLORS['elevated']};
            --border: {COLORS['border']};
            --teal: {COLORS['teal']};
            --gold: {COLORS['gold']};
            --text: {COLORS['text']};
            --muted: {COLORS['muted']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: var(--text);
        }}

        .stApp {{
            background-color: var(--bg);
            color: var(--text);
        }}

        /* Main container spacing — balanced for 1366x768 and 1920x1080 */
        .block-container {{
            padding-top: 0.9rem !important;
            padding-bottom: 1.8rem !important;
            padding-left: 1.8rem !important;
            padding-right: 1.8rem !important;
            max-width: 1480px;
        }}

        header[data-testid="stHeader"] {{
            background-color: transparent !important;
            height: 2.2rem;
        }}

        #MainMenu, footer, .stDeployButton, div[data-testid="stToolbar"] {{
            visibility: hidden !important;
            display: none !important;
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: var(--sidebar) !important;
            border-right: 1px solid var(--border);
        }}
        section[data-testid="stSidebar"] > div {{
            padding-top: 1.25rem;
        }}

        /* Sidebar brand block */
        .brand-box {{
            background: var(--card);
            border: 1px solid var(--border);
            border-left: 3px solid var(--teal);
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 18px;
        }}
        .brand-title {{
            font-size: 1.05rem;
            font-weight: 800;
            color: var(--text);
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.2;
        }}
        .brand-sub {{
            font-size: 0.72rem;
            color: var(--teal);
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-top: 5px;
        }}

        /* Sidebar nav radio buttons as clean pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 6px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background: transparent;
            border: 1px solid transparent;
            border-radius: 8px;
            padding: 9px 12px !important;
            margin: 0 !important;
            transition: background-color 0.15s ease, border-color 0.15s ease;
            cursor: pointer;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background: var(--card);
            border-color: var(--border);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background: rgba(20, 184, 166, 0.14);
            border-color: rgba(20, 184, 166, 0.55);
            border-left: 3px solid var(--teal);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
            font-size: 0.9rem !important;
            font-weight: 600 !important;
            color: var(--text) !important;
        }}
        /* Hide radio circle cleanly */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{
            display: none !important;
        }}

        /* Sidebar dataset coverage footer */
        .sidebar-meta {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px 14px;
            margin-top: 20px;
            font-size: 0.78rem;
            color: var(--muted);
            line-height: 1.55;
        }}
        .sidebar-meta strong {{
            color: var(--text);
            font-weight: 600;
        }}
        .sidebar-meta .meta-label {{
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--gold);
            font-weight: 700;
            margin-bottom: 6px;
            display: block;
        }}

        /* Page header */
        .page-header {{
            border-bottom: 1px solid var(--border);
            padding-bottom: 10px;
            margin-bottom: 14px;
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 16px;
            flex-wrap: wrap;
        }}
        .page-eyebrow {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.10em;
            color: var(--teal);
            margin-bottom: 4px;
        }}
        .page-title {{
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: var(--text);
            margin: 0;
            line-height: 1.15;
        }}
        .page-subtitle {{
            font-size: 0.92rem;
            color: var(--muted);
            margin-top: 5px;
            margin-bottom: 0;
        }}
        .status-pill {{
            background: var(--elevated);
            border: 1px solid var(--border);
            color: var(--text);
            font-size: 0.76rem;
            font-weight: 600;
            padding: 6px 12px;
            border-radius: 6px;
            white-space: nowrap;
        }}
        .status-pill span {{
            color: var(--teal);
        }}

        /* KPI cards */
        .kpi-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-top: 2px solid var(--teal);
            border-radius: 10px;
            padding: 15px 17px;
            height: 100%;
        }}
        .kpi-card.gold {{
            border-top-color: var(--gold);
        }}
        .kpi-card.neutral {{
            border-top-color: var(--border);
        }}
        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--muted);
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: 1.75rem;
            font-weight: 800;
            color: var(--text);
            line-height: 1.1;
            letter-spacing: -0.02em;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-delta {{
            font-size: 0.78rem;
            color: var(--muted);
            margin-top: 6px;
            line-height: 1.3;
        }}

        /* Section cards & insight blocks */
        .section-heading {{
            font-size: 1.04rem;
            font-weight: 700;
            color: var(--text);
            margin: 18px 0 10px 0;
            letter-spacing: -0.01em;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .section-heading::before {{
            content: "";
            display: inline-block;
            width: 4px;
            height: 16px;
            border-radius: 2px;
            background: var(--teal);
        }}
        .insight-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-left: 3px solid var(--teal);
            border-radius: 8px;
            padding: 13px 16px;
            margin-bottom: 10px;
        }}
        .insight-card.gold {{
            border-left-color: var(--gold);
        }}
        .insight-title {{
            font-size: 0.85rem;
            font-weight: 700;
            color: var(--text);
            margin-bottom: 4px;
        }}
        .insight-body {{
            font-size: 0.82rem;
            color: var(--muted);
            line-height: 1.48;
            margin: 0;
        }}

        /* Broadcast-style Match Simulator Scoreboard */
        .scoreboard {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 15px 20px;
            margin-bottom: 12px;
        }}
        .sb-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border);
            padding-bottom: 10px;
            margin-bottom: 16px;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .sb-badge {{
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            padding: 4px 10px;
            border-radius: 5px;
            background: rgba(20, 184, 166, 0.16);
            color: var(--teal);
            border: 1px solid rgba(20, 184, 166, 0.45);
        }}
        .sb-badge.ended {{
            background: rgba(245, 196, 81, 0.16);
            color: var(--gold);
            border-color: rgba(245, 196, 81, 0.45);
        }}
        .sb-venue {{
            font-size: 0.82rem;
            color: var(--muted);
        }}
        .sb-main {{
            display: grid;
            grid-template-columns: 1.3fr auto 1.3fr;
            gap: 16px;
            align-items: center;
        }}
        .sb-score {{
            font-size: 2.55rem;
            font-weight: 800;
            color: var(--text);
            letter-spacing: -0.03em;
            line-height: 1.05;
            font-variant-numeric: tabular-nums;
        }}
        .sb-overs {{
            font-size: 0.92rem;
            color: var(--muted);
            font-weight: 600;
            margin-left: 8px;
        }}
        .sb-team-name {{
            font-size: 0.96rem;
            font-weight: 700;
            color: var(--text);
            margin-bottom: 4px;
        }}
        .sb-team-role {{
            font-size: 0.70rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--muted);
            font-weight: 600;
        }}
        .sb-center {{
            text-align: center;
            background: var(--elevated);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px 18px;
        }}
        .sb-target-label {{
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--gold);
            font-weight: 700;
        }}
        .sb-target-val {{
            font-size: 1.6rem;
            font-weight: 800;
            color: var(--text);
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }}
        .sb-strip {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 10px;
            margin-top: 16px;
            padding-top: 14px;
            border-top: 1px solid var(--border);
        }}
        .sb-stat {{
            background: var(--elevated);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 9px 12px;
            text-align: center;
        }}
        .sb-stat-label {{
            font-size: 0.66rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--muted);
            font-weight: 700;
        }}
        .sb-stat-val {{
            font-size: 1.12rem;
            font-weight: 800;
            color: var(--text);
            margin-top: 3px;
            font-variant-numeric: tabular-nums;
        }}
        .sb-status-line {{
            text-align: center;
            font-size: 0.88rem;
            font-weight: 700;
            color: var(--gold);
            margin-top: 12px;
        }}

        /* Win probability comparison bar */
        .prob-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 13px 20px;
            margin-bottom: 10px;
        }}
        .prob-header {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-bottom: 10px;
            gap: 12px;
        }}
        .prob-team {{
            font-size: 0.84rem;
            font-weight: 700;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .prob-pct {{
            font-size: 2.15rem;
            font-weight: 800;
            line-height: 1;
            font-variant-numeric: tabular-nums;
        }}
        .prob-bar-track {{
            width: 100%;
            height: 20px;
            border-radius: 6px;
            overflow: hidden;
            display: flex;
            background: var(--elevated);
            border: 1px solid var(--border);
        }}
        .prob-bar-left {{
            height: 100%;
            background: var(--teal);
            transition: width 0.25s ease;
        }}
        .prob-bar-right {{
            height: 100%;
            background: var(--gold);
            transition: width 0.25s ease;
        }}

        /* Recent deliveries pills */
        .ball-strip {{
            display: flex;
            gap: 6px;
            flex-wrap: wrap;
            align-items: center;
            margin-top: 8px;
        }}
        .ball-pill {{
            width: 30px;
            height: 30px;
            border-radius: 50%;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.78rem;
            font-weight: 800;
            border: 1px solid var(--border);
            background: var(--elevated);
            color: var(--text);
        }}
        .ball-pill.four {{
            background: rgba(20, 184, 166, 0.22);
            border-color: var(--teal);
            color: var(--teal);
        }}
        .ball-pill.six {{
            background: rgba(245, 196, 81, 0.22);
            border-color: var(--gold);
            color: var(--gold);
        }}
        .ball-pill.wicket {{
            background: rgba(239, 68, 68, 0.22);
            border-color: #EF4444;
            color: #FCA5A5;
        }}

        /* Player / Team Comparison cards */
        .compare-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }}
        .compare-name {{
            font-size: 1.15rem;
            font-weight: 800;
            color: var(--text);
            margin-bottom: 2px;
        }}
        .compare-sub {{
            font-size: 0.76rem;
            color: var(--muted);
            margin-bottom: 12px;
        }}
        .compare-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
        }}
        .compare-stat {{
            background: var(--elevated);
            border: 1px solid var(--border);
            border-radius: 7px;
            padding: 8px 10px;
        }}
        .compare-stat-lbl {{
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--muted);
            font-weight: 700;
        }}
        .compare-stat-val {{
            font-size: 1.02rem;
            font-weight: 800;
            color: var(--text);
            margin-top: 2px;
            font-variant-numeric: tabular-nums;
        }}

        /* Buttons */
        div.stButton > button {{
            background: var(--elevated);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 8px;
            font-weight: 700;
            font-size: 0.88rem;
            padding: 0.55rem 0.9rem;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }}
        div.stButton > button:hover {{
            border-color: var(--teal);
            background: rgba(20, 184, 166, 0.14);
            color: var(--text);
        }}
        div.stButton > button[kind="primary"] {{
            background: var(--teal);
            color: #06211F;
            border-color: var(--teal);
        }}
        div.stButton > button[kind="primary"]:hover {{
            background: #2DD4BF;
            color: #06211F;
        }}

        /* Inputs & Tabs */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: var(--card) !important;
            border-color: var(--border) !important;
            border-radius: 8px !important;
            color: var(--text) !important;
        }}
        button[data-baseweb="tab"] {{
            font-weight: 700 !important;
            font-size: 0.88rem !important;
            color: var(--muted) !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--teal) !important;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid var(--border);
            border-radius: 10px;
            overflow: hidden;
        }}

        @media (max-width: 1100px) {{
            .sb-main {{ grid-template-columns: 1fr; text-align: center; }}
            .sb-strip {{ grid-template-columns: repeat(3, 1fr); }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, subtitle: str, badge_label: str = "", badge_value: str = "") -> None:
    badge_html = ""
    if badge_label and badge_value:
        badge_html = f'<div class="status-pill">{html.escape(badge_label)}: <span>{html.escape(badge_value)}</span></div>'
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <div class="page-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="page-title">{html.escape(title)}</h1>
                <p class="page-subtitle">{html.escape(subtitle)}</p>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", accent: str = "teal") -> None:
    cls = "kpi-card"
    if accent == "gold":
        cls += " gold"
    elif accent == "neutral":
        cls += " neutral"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-delta">{html.escape(delta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(text: str) -> None:
    st.markdown(f'<div class="section-heading">{html.escape(text)}</div>', unsafe_allow_html=True)


def render_insight_card(title: str, body: str, accent: str = "teal") -> None:
    cls = "insight-card gold" if accent == "gold" else "insight-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="insight-title">{html.escape(title)}</div>
            <p class="insight-body">{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    """Apply unified dark navy sports-analytics styling to any Plotly figure."""
    layout = dict(
        height=height,
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(family="Inter, Segoe UI, sans-serif", color=COLORS["text"], size=12),
        margin=dict(l=46, r=22, t=72 if title else 28, b=46),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["muted"], size=11),
            orientation="h",
            yanchor="bottom",
            y=1.015,
            xanchor="left",
            x=0.0,
        ),
        xaxis=dict(
            gridcolor="#1F2D42",
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["muted"], size=11),
            title_font=dict(color=COLORS["muted"], size=12),
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor="#1F2D42",
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["muted"], size=11),
            title_font=dict(color=COLORS["muted"], size=12),
            zeroline=False,
        ),
        hoverlabel=dict(
            bgcolor=COLORS["elevated"],
            bordercolor=COLORS["teal"],
            font=dict(color=COLORS["text"], size=12),
        ),
    )
    if title:
        layout["title"] = dict(
            text=title,
            font=dict(color=COLORS["text"], size=14, family="Inter, Segoe UI, sans-serif"),
            x=0.02,
            xanchor="left",
            y=0.96,
        )
    fig.update_layout(**layout)
    return fig


def team_color(team: str) -> str:
    return TEAM_COLORS.get(team, COLORS["teal"])


def team_short(team: str) -> str:
    return TEAM_SHORT.get(team, "".join(w[0] for w in team.split()[:3]).upper())

