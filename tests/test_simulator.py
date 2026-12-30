"""Comprehensive unit tests for Match Simulator state transitions, edge cases, and ML inference."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MODELS_DIR
from src.simulator import (
    MatchState,
    apply_event,
    explain_with_logistic_regression,
    predict_win_probability,
)


def run_all_tests() -> None:
    lr = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    rf = joblib.load(MODELS_DIR / "random_forest.joblib")
    meta = json.loads((MODELS_DIR / "deployment_model.json").read_text(encoding="utf-8"))
    deployed = lr if meta["selected_key"] == "logistic_regression" else rf

    # 1. Basic live prediction & monotonic directional checks
    s0 = MatchState("Chennai Super Kings", "Mumbai Indians", "Wankhede Stadium", 185, 149, 5, 102)
    p0, t0 = predict_win_probability(s0, deployed)
    assert not t0 and 0.0 < p0 < 1.0, f"Unexpected base prob: {p0}"

    s_dot = apply_event(s0, "dot")
    s_1 = apply_event(s0, "+1")
    s_4 = apply_event(s0, "+4")
    s_6 = apply_event(s0, "+6")
    s_w = apply_event(s0, "wicket")

    p_dot, _ = predict_win_probability(s_dot, deployed)
    p_1, _ = predict_win_probability(s_1, deployed)
    p_4, _ = predict_win_probability(s_4, deployed)
    p_6, _ = predict_win_probability(s_6, deployed)
    p_w, _ = predict_win_probability(s_w, deployed)

    assert s_dot.balls_bowled == 103 and s_dot.runs == 149 and s_dot.wickets == 5
    assert s_1.runs == 150 and s_4.runs == 153 and s_6.runs == 155 and s_w.wickets == 6
    assert p_6 > p_4 > p_1 > p_dot > p_w or (p_6 >= p_4 >= p_1 >= p_dot >= p_w), (
        f"Expected monotonic probs: 6={p_6:.3f}, 4={p_4:.3f}, 1={p_1:.3f}, dot={p_dot:.3f}, w={p_w:.3f}"
    )

    # 2. CRITICAL: Wicket falling at 9 wickets down (all out!)
    s_9down = MatchState("Rajasthan Royals", "Sunrisers Hyderabad", "Eden Gardens", 168, 158, 9, 108)
    s_allout = apply_event(s_9down, "wicket")
    p_ao, t_ao = predict_win_probability(s_allout, deployed)
    assert s_allout.wickets == 10
    assert s_allout.status == "LOST_ALL_OUT"
    assert p_ao == 0.0 and t_ao is True
    # Subsequent event on terminal match must be a no-op
    assert apply_event(s_allout, "+6").runs == s_allout.runs

    # 3. CRITICAL: Wicket at 9 wickets down when scores are LEVEL (target - 1)
    s_9down_lvl = MatchState("Rajasthan Royals", "Sunrisers Hyderabad", "Eden Gardens", 168, 167, 9, 118)
    s_ao_lvl = apply_event(s_9down_lvl, "wicket")
    p_ao_lvl, t_ao_lvl = predict_win_probability(s_ao_lvl, deployed)
    assert s_ao_lvl.status == "LOST_ALL_OUT"
    assert p_ao_lvl == 0.5 and t_ao_lvl is True

    # 4. CRITICAL: Final legal delivery (ball 119 -> 120): Win, Tie, Loss
    s_last_ball_win = MatchState("Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium", 180, 176, 6, 119)
    s_won_last = apply_event(s_last_ball_win, "+4")
    p_wl, t_wl = predict_win_probability(s_won_last, deployed)
    assert s_won_last.balls_bowled == 120 and s_won_last.balls_remaining == 0
    assert s_won_last.status == "WON" and p_wl == 1.0 and t_wl is True
    assert s_won_last.required_run_rate == 0.0

    s_last_ball_tie = MatchState("Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium", 180, 178, 6, 119)
    s_tied = apply_event(s_last_ball_tie, "+1")
    p_tie, t_tie = predict_win_probability(s_tied, deployed)
    assert s_tied.status == "TIE" and p_tie == 0.5 and t_tie is True
    assert s_tied.required_run_rate is None  # no division by zero!

    s_last_ball_loss = MatchState("Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium", 180, 175, 6, 119)
    s_lost = apply_event(s_last_ball_loss, "dot")
    p_lost, t_lost = predict_win_probability(s_lost, deployed)
    assert s_lost.status == "LOST_BALLS" and p_lost == 0.0 and t_lost is True
    assert s_lost.required_run_rate is None

    # 5. Zero balls completed (division-by-zero safety for CRR)
    s_start = MatchState("Gujarat Titans", "Delhi Capitals", "Eden Gardens", 170, 0, 0, 0)
    assert s_start.current_run_rate == 0.0
    p_start, t_start = predict_win_probability(s_start, deployed)
    assert not t_start and 0.0 < p_start < 1.0

    # 6. Invalid inputs validation
    bad_same_team = MatchState("Mumbai Indians", "Mumbai Indians", "Wankhede Stadium", 180, 50, 2, 40)
    assert not bad_same_team.validate()[0]
    bad_wkts = MatchState("Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium", 180, 50, 11, 40)
    assert not bad_wkts.validate()[0]
    bad_balls = MatchState("Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium", 180, 50, 2, 125)
    assert not bad_balls.validate()[0]
    bad_target = MatchState("Mumbai Indians", "Chennai Super Kings", "Wankhede Stadium", 0, 0, 0, 0)
    assert not bad_target.validate()[0]

    # 7. Logistic Regression exact explanation check
    contribs = explain_with_logistic_regression(s0, lr)
    assert len(contribs) == 13  # 10 numeric + 3 categorical groups
    assert all(isinstance(c["contribution"], float) for c in contribs)

    # 8. Target achieved early with 6
    s_early = MatchState("Kolkata Knight Riders", "Royal Challengers Bangalore", "Eden Gardens", 150, 148, 3, 95)
    s_early_win = apply_event(s_early, "+6")
    assert s_early_win.status == "WON"
    p_ew, t_ew = predict_win_probability(s_early_win, deployed)
    assert p_ew == 1.0 and t_ew is True

    # 9. Verify unseen venue/team graceful handling (OneHotEncoder handle_unknown='ignore')
    s_unseen = MatchState("Unknown XI", "Mumbai Indians", "Unknown Stadium", 170, 90, 3, 60)
    p_un, t_un = predict_win_probability(s_unseen, deployed)
    assert not t_un and 0.0 < p_un < 1.0

    # 10. RF inference sanity
    p_rf, t_rf = predict_win_probability(s0, rf)
    assert not t_rf and 0.0 < p_rf < 1.0

    print("ALL 10 SIMULATOR TEST SUITES PASSED!")
    print(f"Sample state (CSK 149/5 vs MI, target 185, 18 balls left): Deployed={p0*100:.1f}%, +6={p_6*100:.1f}%, +4={p_4*100:.1f}%, +1={p_1*100:.1f}%, dot={p_dot*100:.1f}%, W={p_w*100:.1f}%, RF={p_rf*100:.1f}%")


if __name__ == "__main__":
    run_all_tests()

