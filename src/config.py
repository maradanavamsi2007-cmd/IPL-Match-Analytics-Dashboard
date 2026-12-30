"""Central configuration, design tokens, and team metadata."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_CSV_PATH = DATA_DIR / "ball_by_ball_ipl.csv"
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DOCS_DIR = BASE_DIR / "docs"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

# Design System Colors (strictly matched to dark navy sports intelligence spec)
COLORS = {
    "bg": "#080D18",
    "sidebar": "#0C1322",
    "card": "#131E30",
    "elevated": "#182438",
    "border": "#263449",
    "teal": "#14B8A6",
    "teal_soft": "rgba(20, 184, 166, 0.16)",
    "gold": "#F5C451",
    "gold_soft": "rgba(245, 196, 81, 0.16)",
    "danger": "#EF4444",
    "danger_soft": "rgba(239, 68, 68, 0.16)",
    "info": "#38BDF8",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "subtle": "#64748B",
}

# Official franchise rename normalization (keeps distinct defunct franchises separate)
TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

# Short codes for compact scoreboards and charts
TEAM_SHORT = {
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Royal Challengers Bangalore": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Sunrisers Hyderabad": "SRH",
    "Rajasthan Royals": "RR",
    "Delhi Capitals": "DC",
    "Punjab Kings": "PBKS",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    "Deccan Chargers": "DCH",
    "Pune Warriors": "PW",
    "Gujarat Lions": "GL",
    "Rising Pune Supergiant": "RPS",
    "Kochi Tuskers Kerala": "KTK",
}

# Refined broadcast-grade team accent colors (high contrast on #080D18 / #131E30)
TEAM_COLORS = {
    "Chennai Super Kings": "#F5C451",
    "Mumbai Indians": "#3B82F6",
    "Royal Challengers Bangalore": "#EF4444",
    "Kolkata Knight Riders": "#A855F7",
    "Sunrisers Hyderabad": "#F97316",
    "Rajasthan Royals": "#EC4899",
    "Delhi Capitals": "#38BDF8",
    "Punjab Kings": "#F43F5E",
    "Gujarat Titans": "#2DD4BF",
    "Lucknow Super Giants": "#22D3EE",
    "Deccan Chargers": "#94A3B8",
    "Pune Warriors": "#0EA5E9",
    "Gujarat Lions": "#FB923C",
    "Rising Pune Supergiant": "#C084FC",
    "Kochi Tuskers Kerala": "#E879F9",
}

NUMERIC_FEATURES = [
    "runs_required",
    "balls_remaining",
    "wickets_remaining",
    "current_score",
    "target_score",
    "current_run_rate",
    "required_run_rate",
    "run_rate_diff",
    "wickets_x_balls",
    "runs_per_wicket_needed",
]

CATEGORICAL_FEATURES = [
    "batting_team",
    "bowling_team",
    "venue",
]

FEATURE_LABELS = {
    "runs_required": "Runs Required",
    "balls_remaining": "Balls Remaining",
    "wickets_remaining": "Wickets in Hand",
    "current_score": "Current Score",
    "target_score": "Target Score",
    "current_run_rate": "Current Run Rate (CRR)",
    "required_run_rate": "Required Run Rate (RRR)",
    "run_rate_diff": "Run Rate Differential (CRR − RRR)",
    "wickets_x_balls": "Resources (Wickets × Balls)",
    "runs_per_wicket_needed": "Runs Needed per Wicket",
    "batting_team": "Batting Team",
    "bowling_team": "Bowling Team",
    "venue": "Venue",
}

ACTIVE_IPL_TEAMS = [
    "Chennai Super Kings",
    "Mumbai Indians",
    "Royal Challengers Bangalore",
    "Kolkata Knight Riders",
    "Sunrisers Hyderabad",
    "Rajasthan Royals",
    "Delhi Capitals",
    "Punjab Kings",
    "Gujarat Titans",
    "Lucknow Super Giants",
]

PAGES = [
    ("Overview", ":material/dashboard:"),
    ("Team Intelligence", ":material/groups:"),
    ("Player Intelligence", ":material/sports_cricket:"),
    ("Match Simulator", ":material/speed:"),
    ("Data Science & Model Lab", ":material/science:"),
]

