"""Pure state-machine and ML win-probability engine for the second-innings Match Simulator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_FEATURES, FEATURE_LABELS, NUMERIC_FEATURES


@dataclass
class MatchState:
    batting_team: str
    bowling_team: str
    venue: str
    target: int
    runs: int
    wickets: int
    balls_bowled: int
    history: list[dict[str, Any]] = field(default_factory=list)

    def validate(self) -> tuple[bool, str]:
        if self.batting_team == self.bowling_team:
            return False, "Batting team and bowling team must be different."
        if self.target < 1 or self.target > 400:
            return False, "Target score must be between 1 and 400."
        if self.runs < 0 or self.runs > 400:
            return False, "Current score must be between 0 and 400."
        if self.wickets < 0 or self.wickets > 10:
            return False, "Wickets lost must be between 0 and 10."
        if self.balls_bowled < 0 or self.balls_bowled > 120:
            return False, "Balls completed must be between 0 and 120."
        return True, ""

    @property
    def balls_remaining(self) -> int:
        return max(0, 120 - self.balls_bowled)

    @property
    def wickets_remaining(self) -> int:
        return max(0, 10 - self.wickets)

    @property
    def runs_required(self) -> int:
        return max(0, self.target - self.runs)

    @property
    def overs_str(self) -> str:
        return f"{self.balls_bowled // 6}.{self.balls_bowled % 6}"

    @property
    def current_run_rate(self) -> float:
        if self.balls_bowled <= 0:
            return 0.0
        return self.runs / (self.balls_bowled / 6.0)

    @property
    def required_run_rate(self) -> float | None:
        if self.runs_required == 0:
            return 0.0
        if self.balls_remaining <= 0:
            return None
        return self.runs_required / (self.balls_remaining / 6.0)

    @property
    def status(self) -> str:
        """Return match status: 'LIVE', 'WON', 'LOST_ALL_OUT', 'LOST_BALLS', or 'TIE'."""
        if self.runs >= self.target:
            return "WON"
        if self.wickets >= 10:
            return "LOST_ALL_OUT"
        if self.balls_bowled >= 120:
            if self.runs == self.target - 1:
                return "TIE"
            return "LOST_BALLS"
        return "LIVE"

    @property
    def status_message(self) -> str:
        st = self.status
        if st == "WON":
            return f"{self.batting_team} won by {self.wickets_remaining} wicket{'s' if self.wickets_remaining != 1 else ''} ({self.balls_remaining} ball{'s' if self.balls_remaining != 1 else ''} left)"
        if st == "LOST_ALL_OUT":
            margin = (self.target - 1) - self.runs
            if margin == 0:
                return "Match Tied (all out on level score)"
            return f"{self.bowling_team} won by {margin} run{'s' if margin != 1 else ''} (all out)"
        if st == "TIE":
            return "Match Tied — scores level after 20.0 overs"
        if st == "LOST_BALLS":
            margin = (self.target - 1) - self.runs
            return f"{self.bowling_team} won by {margin} run{'s' if margin != 1 else ''}"
        return f"Need {self.runs_required} run{'s' if self.runs_required != 1 else ''} from {self.balls_remaining} ball{'s' if self.balls_remaining != 1 else ''}"

    def to_feature_df(self) -> pd.DataFrame:
        balls_rem = self.balls_remaining
        crr = self.current_run_rate
        rrr_raw = self.runs_required / (balls_rem / 6.0) if balls_rem > 0 else 36.0
        rrr = float(np.clip(rrr_raw, 0.0, 36.0))
        wkts_rem = self.wickets_remaining
        row = {
            "runs_required": float(self.runs_required),
            "balls_remaining": float(balls_rem),
            "wickets_remaining": float(wkts_rem),
            "current_score": float(self.runs),
            "target_score": float(self.target),
            "current_run_rate": float(crr),
            "required_run_rate": rrr,
            "run_rate_diff": float(crr - rrr),
            "wickets_x_balls": float(wkts_rem * balls_rem),
            "runs_per_wicket_needed": float(self.runs_required / max(wkts_rem, 1)),
            "batting_team": self.batting_team,
            "bowling_team": self.bowling_team,
            "venue": self.venue,
        }
        return pd.DataFrame([row])


def apply_event(state: MatchState, event: str) -> MatchState:
    """Apply a legal delivery event and return a new MatchState without mutating on terminal state."""
    if state.status != "LIVE":
        return state

    runs_added = 0
    wickets_added = 0
    if event == "dot":
        label = "0"
    elif event == "+1":
        runs_added = 1
        label = "1"
    elif event == "+4":
        runs_added = 4
        label = "4"
    elif event == "+6":
        runs_added = 6
        label = "6"
    elif event == "wicket":
        wickets_added = 1
        label = "W"
    else:
        raise ValueError(f"Unknown event: {event}")

    new_balls = min(120, state.balls_bowled + 1)
    new_runs = state.runs + runs_added
    new_wickets = min(10, state.wickets + wickets_added)
    new_history = list(state.history) + [
        {
            "ball_num": new_balls,
            "over": f"{new_balls // 6}.{new_balls % 6}",
            "event": label,
            "score": f"{new_runs}/{new_wickets}",
            "runs_total": new_runs,
            "wickets_total": new_wickets,
        }
    ]
    return MatchState(
        batting_team=state.batting_team,
        bowling_team=state.bowling_team,
        venue=state.venue,
        target=state.target,
        runs=new_runs,
        wickets=new_wickets,
        balls_bowled=new_balls,
        history=new_history,
    )


def predict_win_probability(state: MatchState, model: Any) -> tuple[float, bool]:
    """Return (batting_team_win_prob, is_terminal_rule_result)."""
    st = state.status
    if st == "WON":
        return 1.0, True
    if st == "LOST_ALL_OUT":
        # Note: if all out level (rare edge case when target-1 == runs)
        return (0.5, True) if state.runs == state.target - 1 else (0.0, True)
    if st == "TIE":
        return 0.5, True
    if st == "LOST_BALLS":
        return 0.0, True

    valid, msg = state.validate()
    if not valid:
        raise ValueError(msg)

    X = state.to_feature_df()
    prob = float(model.predict_proba(X)[0, 1])
    return float(np.clip(prob, 0.0, 1.0)), False


def explain_with_logistic_regression(state: MatchState, lr_pipeline: Any) -> list[dict[str, Any]]:
    """Compute exact additive log-odds contributions from the Logistic Regression pipeline."""
    X = state.to_feature_df()
    pre = lr_pipeline.named_steps["pre"]
    clf = lr_pipeline.named_steps["clf"]

    X_num_scaled = pre.named_transformers_["num"].transform(X[NUMERIC_FEATURES])[0]
    cat_encoder = pre.named_transformers_["cat"]
    X_cat = cat_encoder.transform(X[CATEGORICAL_FEATURES])[0]
    coefs = clf.coef_[0]

    contributions: list[dict[str, Any]] = []
    for i, feat in enumerate(NUMERIC_FEATURES):
        contrib = float(X_num_scaled[i] * coefs[i])
        raw_val = float(X[feat].iloc[0])
        contributions.append(
            {
                "factor": FEATURE_LABELS.get(feat, feat),
                "value": f"{raw_val:.2f}" if isinstance(raw_val, float) and feat in ("current_run_rate", "required_run_rate", "run_rate_diff", "runs_per_wicket_needed") else f"{int(round(raw_val))}",
                "contribution": contrib,
                "direction": "Helps Chase" if contrib >= 0 else "Hurts Chase",
            }
        )

    # Sum categorical contributions per original field (batting_team, bowling_team, venue)
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    offset = len(NUMERIC_FEATURES)
    cat_totals = {c: 0.0 for c in CATEGORICAL_FEATURES}
    for j, cname in enumerate(cat_names):
        if X_cat[j] != 0:
            for c in CATEGORICAL_FEATURES:
                if cname.startswith(f"{c}_"):
                    cat_totals[c] += float(X_cat[j] * coefs[offset + j])
                    break

    for c in CATEGORICAL_FEATURES:
        contributions.append(
            {
                "factor": f"{FEATURE_LABELS[c]} ({X[c].iloc[0]})",
                "value": str(X[c].iloc[0]),
                "contribution": cat_totals[c],
                "direction": "Helps Chase" if cat_totals[c] >= 0 else "Hurts Chase",
            }
        )

    contributions.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return contributions

