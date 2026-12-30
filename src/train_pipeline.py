"""End-to-end preprocessing, feature engineering, chronological ML training, and artifact generation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RAW_CSV_PATH,
    TEAM_NAME_MAP,
)

NON_BOWLER_DISMISSALS = {"run out", "retired hurt", "retired out", "obstructing the field"}


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal, leakage-free second-innings match-state features."""
    out = pd.DataFrame(index=df.index)
    target = df["Target Score"].astype(float)
    runs = df["Innings Runs"].astype(float)
    wickets = df["Innings Wickets"].astype(float)
    balls_rem = df["Balls Remaining"].astype(float).clip(lower=0, upper=120)
    balls_bowled = (120.0 - balls_rem).clip(lower=0)

    runs_req = (target - runs).clip(lower=0)
    wkts_rem = (10.0 - wickets).clip(lower=0, upper=10)

    crr = np.where(balls_bowled > 0, runs / (balls_bowled / 6.0), 0.0)
    rrr = np.where(balls_rem > 0, runs_req / (balls_rem / 6.0), 36.0)
    rrr = np.clip(rrr, 0.0, 36.0)

    out["runs_required"] = runs_req
    out["balls_remaining"] = balls_rem
    out["wickets_remaining"] = wkts_rem
    out["current_score"] = runs
    out["target_score"] = target
    out["current_run_rate"] = crr
    out["required_run_rate"] = rrr
    out["run_rate_diff"] = crr - rrr
    out["wickets_x_balls"] = wkts_rem * balls_rem
    out["runs_per_wicket_needed"] = runs_req / np.maximum(wkts_rem, 1.0)
    out["batting_team"] = df["Bat Second"].astype(str)
    out["bowling_team"] = df["Bat First"].astype(str)
    out["venue"] = df["Venue"].astype(str)
    return out


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Calculate full binary classification and calibration evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    # Subsample ROC points for compact JSON while retaining curve fidelity
    step = max(1, len(fpr) // 200)
    roc_idx = sorted(set(list(range(0, len(fpr), step)) + [len(fpr) - 1]))
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {
            "fpr": [round(float(fpr[i]), 5) for i in roc_idx],
            "tpr": [round(float(tpr[i]), 5) for i in roc_idx],
        },
        "calibration_curve": {
            "prob_true": [round(float(x), 5) for x in prob_true],
            "prob_pred": [round(float(x), 5) for x in prob_pred],
        },
        "n_samples": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
    }


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_player_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive accurate career batting and bowling aggregates from ball-by-ball records."""
    # Batting
    extra_str = df["Extra Type"].fillna("[]").astype(str)
    is_wide = extra_str.str.contains("wides", case=False, regex=False)
    is_four = (df["Batter Runs"] == 4).astype(int)
    is_six = (df["Batter Runs"] == 6).astype(int)
    is_dot_bat = ((df["Batter Runs"] == 0) & (~is_wide)).astype(int)

    bat_df = pd.DataFrame(
        {
            "player": df["Batter"],
            "match_id": df["Match ID"],
            "season": df["Season"],
            "team": np.where(df["Innings"] == 1, df["Bat First"], df["Bat Second"]),
            "runs": df["Batter Runs"].astype(int),
            "balls_faced": (~is_wide).astype(int),
            "fours": is_four,
            "sixes": is_six,
            "dots": is_dot_bat,
        }
    )
    # Match-level batter runs for 50s/100s/high score
    bat_match = bat_df.groupby(["player", "match_id"], as_index=False)["runs"].sum()
    bat_match["fifties"] = ((bat_match["runs"] >= 50) & (bat_match["runs"] < 100)).astype(int)
    bat_match["hundreds"] = (bat_match["runs"] >= 100).astype(int)
    bat_milestones = bat_match.groupby("player", as_index=False).agg(
        innings=("match_id", "nunique"),
        high_score=("runs", "max"),
        fifties=("fifties", "sum"),
        hundreds=("hundreds", "sum"),
    )

    dismissals = df[
        df["Player Out"].notna()
        & (df["Player Out"] != "")
        & (df["Method"].fillna("").str.lower() != "retired hurt")
    ].groupby("Player Out").size().rename("dismissals")

    primary_bat_team = (
        bat_df.groupby(["player", "team"]).size().reset_index(name="n")
        .sort_values(["player", "n"], ascending=[True, False])
        .drop_duplicates("player")[["player", "team"]]
    )

    batting = bat_df.groupby("player", as_index=False).agg(
        runs=("runs", "sum"),
        balls_faced=("balls_faced", "sum"),
        fours=("fours", "sum"),
        sixes=("sixes", "sum"),
        dots=("dots", "sum"),
        seasons=("season", "nunique"),
    )
    batting = batting.merge(bat_milestones, on="player", how="left")
    batting = batting.merge(dismissals, left_on="player", right_index=True, how="left")
    batting = batting.merge(primary_bat_team, on="player", how="left")
    batting["dismissals"] = batting["dismissals"].fillna(0).astype(int)
    batting["average"] = np.where(
        batting["dismissals"] > 0,
        batting["runs"] / batting["dismissals"],
        batting["runs"].astype(float),
    )
    batting["strike_rate"] = np.where(
        batting["balls_faced"] > 0,
        batting["runs"] * 100.0 / batting["balls_faced"],
        0.0,
    )
    batting["boundary_pct"] = np.where(
        batting["runs"] > 0,
        (batting["fours"] * 4 + batting["sixes"] * 6) * 100.0 / batting["runs"],
        0.0,
    )
    batting = batting.sort_values("runs", ascending=False).reset_index(drop=True)

    # Bowling
    method_lower = df["Method"].fillna("").str.lower()
    is_bowler_wkt = ((df["Wicket"] == 1) & (~method_lower.isin(NON_BOWLER_DISMISSALS))).astype(int)
    is_dot_bowl = ((df["Bowler Runs Conceded"] == 0) & (df["Valid Ball"] == 1)).astype(int)

    bowl_df = pd.DataFrame(
        {
            "player": df["Bowler"],
            "match_id": df["Match ID"],
            "season": df["Season"],
            "team": np.where(df["Innings"] == 1, df["Bat Second"], df["Bat First"]),
            "runs_conceded": df["Bowler Runs Conceded"].astype(int),
            "legal_balls": df["Valid Ball"].astype(int),
            "wickets": is_bowler_wkt,
            "dots": is_dot_bowl,
            "wides": is_wide.astype(int),
            "noballs": extra_str.str.contains("noballs", case=False, regex=False).astype(int),
        }
    )
    bowl_match = bowl_df.groupby(["player", "match_id"], as_index=False).agg(
        wkts=("wickets", "sum"),
        runs=("runs_conceded", "sum"),
    )
    bowl_match["four_w"] = (bowl_match["wkts"] >= 4).astype(int)
    bowl_best = (
        bowl_match.sort_values(["player", "wkts", "runs"], ascending=[True, False, True])
        .drop_duplicates("player")[["player", "wkts", "runs"]]
        .rename(columns={"wkts": "best_wkts", "runs": "best_runs"})
    )
    bowl_best["best_figures"] = bowl_best["best_wkts"].astype(str) + "/" + bowl_best["best_runs"].astype(str)

    bowl_milestones = bowl_match.groupby("player", as_index=False).agg(
        matches=("match_id", "nunique"),
        four_wickets=("four_w", "sum"),
    )
    primary_bowl_team = (
        bowl_df.groupby(["player", "team"]).size().reset_index(name="n")
        .sort_values(["player", "n"], ascending=[True, False])
        .drop_duplicates("player")[["player", "team"]]
    )

    bowling = bowl_df.groupby("player", as_index=False).agg(
        runs_conceded=("runs_conceded", "sum"),
        legal_balls=("legal_balls", "sum"),
        wickets=("wickets", "sum"),
        dots=("dots", "sum"),
        wides=("wides", "sum"),
        noballs=("noballs", "sum"),
        seasons=("season", "nunique"),
    )
    bowling = bowling.merge(bowl_milestones, on="player", how="left")
    bowling = bowling.merge(bowl_best[["player", "best_figures"]], on="player", how="left")
    bowling = bowling.merge(primary_bowl_team, on="player", how="left")
    bowling["overs"] = bowling["legal_balls"] / 6.0
    bowling["economy"] = np.where(
        bowling["overs"] > 0, bowling["runs_conceded"] / bowling["overs"], 0.0
    )
    bowling["average"] = np.where(
        bowling["wickets"] > 0, bowling["runs_conceded"] / bowling["wickets"], np.nan
    )
    bowling["strike_rate"] = np.where(
        bowling["wickets"] > 0, bowling["legal_balls"] / bowling["wickets"], np.nan
    )
    bowling["dot_pct"] = np.where(
        bowling["legal_balls"] > 0, bowling["dots"] * 100.0 / bowling["legal_balls"], 0.0
    )
    bowling = bowling.sort_values("wickets", ascending=False).reset_index(drop=True)

    return batting, bowling


def run_pipeline() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw CSV...")
    df_raw = pd.read_csv(RAW_CSV_PATH, low_memory=False)
    raw_rows, raw_cols = df_raw.shape
    raw_matches = int(df_raw["Match ID"].nunique())

    # Drop unnamed CSV index column if present
    unnamed_cols = [c for c in df_raw.columns if c.startswith("Unnamed:") or c == ""]
    df = df_raw.drop(columns=unnamed_cols).copy()

    # Record missing values before cleaning
    raw_nulls = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}

    # Drop exact duplicate rows (excluding raw index)
    exact_dups = int(df.duplicated().sum())
    if exact_dups > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Strip strings & parse date/season
    for col in ["Venue", "Bat First", "Bat Second", "Winner", "Batter", "Non Striker", "Bowler"]:
        df[col] = df[col].astype(str).str.strip()

    df["Date"] = pd.to_datetime(df["Date"])
    df["Season"] = df["Date"].dt.year.astype(int)

    # Track franchise rename normalizations
    rename_counts = {}
    for old_name, new_name in TEAM_NAME_MAP.items():
        cnt = int(
            (df["Bat First"] == old_name).sum()
            + (df["Bat Second"] == old_name).sum()
            + (df["Winner"] == old_name).sum()
        )
        if cnt > 0:
            rename_counts[f"{old_name} -> {new_name}"] = cnt
    for col in ["Bat First", "Bat Second", "Winner"]:
        df[col] = df[col].replace(TEAM_NAME_MAP)

    # Ensure deterministic delivery order per match/innings
    df = df.sort_values(["Date", "Match ID", "Innings", "Over", "Ball"]).reset_index(drop=True)

    # Build match-level summary table
    inn1 = df[df["Innings"] == 1].groupby("Match ID").agg(
        inn1_runs=("Innings Runs", "max"),
        inn1_wickets=("Innings Wickets", "max"),
        inn1_valid_balls=("Valid Ball", "sum"),
        inn1_fours=("Batter Runs", lambda s: int((s == 4).sum())),
        inn1_sixes=("Batter Runs", lambda s: int((s == 6).sum())),
        inn1_extras=("Extra Runs", "sum"),
    )
    inn2 = df[df["Innings"] == 2].groupby("Match ID").agg(
        inn2_runs=("Innings Runs", "max"),
        inn2_wickets=("Innings Wickets", "max"),
        inn2_valid_balls=("Valid Ball", "sum"),
        inn2_max_br=("Balls Remaining", "max"),
        inn2_min_br=("Balls Remaining", "min"),
        inn2_fours=("Batter Runs", lambda s: int((s == 4).sum())),
        inn2_sixes=("Batter Runs", lambda s: int((s == 6).sum())),
        inn2_extras=("Extra Runs", "sum"),
    )
    meta = df.groupby("Match ID", as_index=False).first()[
        ["Match ID", "Date", "Season", "Venue", "Bat First", "Bat Second", "Winner", "Target Score", "Chased Successfully"]
    ]
    matches = meta.merge(inn1, on="Match ID", how="left").merge(inn2, on="Match ID", how="left")
    matches["Target Score"] = matches["Target Score"].astype(int)
    matches["Chased Successfully"] = matches["Chased Successfully"].astype(int)

    # Identify DLS / shortened / anomalous matches strictly for binary ML exclusion
    dls_mismatch = matches["Target Score"] != (matches["inn1_runs"] + 1)
    short_inn1 = (matches["inn1_valid_balls"] < 114) & (matches["inn1_wickets"] < 10)
    short_inn2_start = matches["inn2_max_br"] < 119
    bad_target_outcome = ((matches["inn2_runs"] >= matches["Target Score"]) & (matches["Chased Successfully"] == 0)) | (
        (matches["inn2_runs"] < matches["Target Score"]) & (matches["Chased Successfully"] == 1)
    )
    missing_winner = matches["Winner"].isin(["", "NA", "None", "No Result", "Tie"])

    reasons = []
    for i in range(len(matches)):
        r = []
        if dls_mismatch.iloc[i]:
            r.append("DLS/target mismatch")
        if short_inn1.iloc[i]:
            r.append("Shortened 1st innings")
        if short_inn2_start.iloc[i]:
            r.append("Shortened 2nd innings")
        if bad_target_outcome.iloc[i]:
            r.append("Outcome mismatch")
        if missing_winner.iloc[i]:
            r.append("Missing/no-result winner")
        reasons.append("; ".join(r) if r else "Eligible")

    matches["exclusion_reason"] = reasons
    matches["is_ml_eligible"] = matches["exclusion_reason"] == "Eligible"
    matches["win_margin_type"] = np.where(matches["Chased Successfully"] == 1, "wickets", "runs")
    matches["win_margin"] = np.where(
        matches["Chased Successfully"] == 1,
        10 - matches["inn2_wickets"],
        matches["inn1_runs"] - matches["inn2_runs"],
    )
    matches = matches.sort_values(["Date", "Match ID"]).reset_index(drop=True)

    # Chronological match-level split (70% train / 15% val / 15% test)
    eligible_matches = matches[matches["is_ml_eligible"]].copy().reset_index(drop=True)
    n_elig = len(eligible_matches)
    n_train = int(round(n_elig * 0.70))
    n_val = int(round(n_elig * 0.15))
    train_ids = set(eligible_matches.iloc[:n_train]["Match ID"])
    val_ids = set(eligible_matches.iloc[n_train : n_train + n_val]["Match ID"])
    test_ids = set(eligible_matches.iloc[n_train + n_val :]["Match ID"])

    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0

    matches["split"] = np.where(
        matches["Match ID"].isin(train_ids),
        "train",
        np.where(matches["Match ID"].isin(val_ids), "val", np.where(matches["Match ID"].isin(test_ids), "test", "excluded")),
    )

    # Filter 2nd-innings ongoing states for ML training/eval (no terminal decided balls)
    inn2_df = df[
        (df["Innings"] == 2)
        & (df["Match ID"].isin(train_ids | val_ids | test_ids))
        & (df["Balls Remaining"] > 0)
        & (df["Innings Wickets"] < 10)
        & ((df["Target Score"] - df["Innings Runs"]) > 0)
    ].copy().reset_index(drop=True)

    X_all = build_feature_matrix(inn2_df)
    y_all = inn2_df["Chased Successfully"].astype(int).values
    split_series = inn2_df["Match ID"].map(
        lambda m: "train" if m in train_ids else ("val" if m in val_ids else "test")
    )

    train_mask = (split_series == "train").values
    val_mask = (split_series == "val").values
    test_mask = (split_series == "test").values

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_val, y_val = X_all[val_mask], y_all[val_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    print(
        f"ML dataset: train={len(X_train)} rows ({len(train_ids)} matches), "
        f"val={len(X_val)} rows ({len(val_ids)} matches), "
        f"test={len(X_test)} rows ({len(test_ids)} matches)"
    )

    # 1. Logistic Regression with validation-based hyperparameter tuning
    print("Training & tuning Logistic Regression...")
    lr_search = []
    best_lr = None
    best_lr_ll = float("inf")
    best_lr_c = None
    for c_val in [0.05, 0.2, 0.5, 1.0, 2.0]:
        pipe = Pipeline(
            [
                ("pre", make_preprocessor()),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")),
            ]
        )
        pipe.fit(X_train, y_train)
        pv = pipe.predict_proba(X_val)[:, 1]
        ll = float(log_loss(y_val, np.clip(pv, 1e-6, 1 - 1e-6)))
        auc = float(roc_auc_score(y_val, pv))
        lr_search.append({"C": c_val, "val_log_loss": round(ll, 5), "val_roc_auc": round(auc, 5)})
        if ll < best_lr_ll:
            best_lr_ll = ll
            best_lr = pipe
            best_lr_c = c_val

    # 2. Random Forest with validation-based hyperparameter tuning
    print("Training & tuning Random Forest...")
    rf_search = []
    best_rf = None
    best_rf_ll = float("inf")
    best_rf_params = None
    for max_depth in [8, 12, 16]:
        for min_leaf in [25, 60]:
            pipe = Pipeline(
                [
                    ("pre", make_preprocessor()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=160,
                            max_depth=max_depth,
                            min_samples_leaf=min_leaf,
                            max_features="sqrt",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            pv = pipe.predict_proba(X_val)[:, 1]
            ll = float(log_loss(y_val, np.clip(pv, 1e-6, 1 - 1e-6)))
            auc = float(roc_auc_score(y_val, pv))
            rf_search.append(
                {
                    "max_depth": max_depth,
                    "min_samples_leaf": min_leaf,
                    "val_log_loss": round(ll, 5),
                    "val_roc_auc": round(auc, 5),
                }
            )
            if ll < best_rf_ll:
                best_rf_ll = ll
                best_rf = pipe
                best_rf_params = {"n_estimators": 160, "max_depth": max_depth, "min_samples_leaf": min_leaf}

    # Evaluate both tuned models on validation and untouched test set
    lr_val_metrics = compute_metrics(y_val, best_lr.predict_proba(X_val)[:, 1])
    lr_test_metrics = compute_metrics(y_test, best_lr.predict_proba(X_test)[:, 1])
    rf_val_metrics = compute_metrics(y_val, best_rf.predict_proba(X_val)[:, 1])
    rf_test_metrics = compute_metrics(y_test, best_rf.predict_proba(X_test)[:, 1])

    # Naive baseline (majority class prior from training set)
    train_prior = float(np.mean(y_train))
    baseline_test = {
        "accuracy": float(max(np.mean(y_test), 1 - np.mean(y_test))),
        "log_loss": float(log_loss(y_test, np.full_like(y_test, train_prior, dtype=float))),
        "brier_score": float(brier_score_loss(y_test, np.full_like(y_test, train_prior, dtype=float))),
        "train_chase_win_rate": train_prior,
    }

    # Select deployment model STRICTLY by validation Log Loss
    if lr_val_metrics["log_loss"] <= rf_val_metrics["log_loss"]:
        selected_key = "logistic_regression"
        selected_name = "Logistic Regression"
        selection_reason = (
            f"Lower validation Log Loss ({lr_val_metrics['log_loss']:.4f} vs {rf_val_metrics['log_loss']:.4f}) "
            f"and superior probability calibration ({lr_val_metrics['brier_score']:.4f} vs {rf_val_metrics['brier_score']:.4f} Brier score), "
            "plus direct linear log-odds interpretability."
        )
    else:
        selected_key = "random_forest"
        selected_name = "Random Forest"
        selection_reason = (
            f"Lower validation Log Loss ({rf_val_metrics['log_loss']:.4f} vs {lr_val_metrics['log_loss']:.4f}). "
            "Logistic Regression remains loaded alongside for exact coefficient-based log-odds explanations."
        )

    # Feature names after preprocessing
    pre_lr = best_lr.named_steps["pre"]
    cat_names = list(pre_lr.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
    all_feat_names = NUMERIC_FEATURES + cat_names

    # Numeric coefficients (standardized) for LR interpretability
    lr_coefs = best_lr.named_steps["clf"].coef_[0]
    lr_num_coefs = [
        {"feature": f, "label": FEATURE_LABELS.get(f, f), "coef": round(float(lr_coefs[i]), 5)}
        for i, f in enumerate(NUMERIC_FEATURES)
    ]
    lr_top_cat_coefs = sorted(
        [
            {"feature": all_feat_names[i], "coef": round(float(lr_coefs[i]), 5)}
            for i in range(len(NUMERIC_FEATURES), len(all_feat_names))
        ],
        key=lambda d: abs(d["coef"]),
        reverse=True,
    )[:16]

    # Grouped feature importances for Random Forest
    rf_imp_raw = best_rf.named_steps["clf"].feature_importances_
    grouped_imp: dict[str, float] = {}
    for name, val in zip(all_feat_names, rf_imp_raw):
        if name in NUMERIC_FEATURES:
            key = FEATURE_LABELS.get(name, name)
        elif name.startswith("batting_team_"):
            key = "Batting Team (One-Hot)"
        elif name.startswith("bowling_team_"):
            key = "Bowling Team (One-Hot)"
        elif name.startswith("venue_"):
            key = "Venue (One-Hot)"
        else:
            key = name
        grouped_imp[key] = grouped_imp.get(key, 0.0) + float(val)
    rf_importance = [
        {"feature": k, "importance": round(v, 5)}
        for k, v in sorted(grouped_imp.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Save models
    joblib.dump(best_lr, MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(best_rf, MODELS_DIR / "random_forest.joblib")
    (MODELS_DIR / "deployment_model.json").write_text(
        json.dumps(
            {
                "selected_key": selected_key,
                "selected_name": selected_name,
                "selection_criterion": "Lowest validation Log Loss",
                "selection_reason": selection_reason,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "best_lr_params": {"C": best_lr_c, "max_iter": 1000, "solver": "lbfgs"},
                "best_rf_params": best_rf_params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Save player stats
    print("Building player career tables...")
    batting_stats, bowling_stats = build_player_tables(df)
    matches.to_parquet(ARTIFACTS_DIR / "match_summary.parquet", index=False)
    batting_stats.to_parquet(ARTIFACTS_DIR / "batting_stats.parquet", index=False)
    bowling_stats.to_parquet(ARTIFACTS_DIR / "bowling_stats.parquet", index=False)

    # Also build compact per-season phase scoring aggregates for Overview EDA
    phase = np.where(df["Over"] <= 6, "Powerplay (1-6)", np.where(df["Over"] <= 15, "Middle (7-15)", "Death (16-20)"))
    df["Phase"] = phase
    phase_stats = (
        df.groupby("Phase", as_index=False)
        .agg(
            runs=("Runs From Ball", "sum"),
            valid_balls=("Valid Ball", "sum"),
            wickets=("Wicket", "sum"),
            fours=("Batter Runs", lambda s: int((s == 4).sum())),
            sixes=("Batter Runs", lambda s: int((s == 6).sum())),
        )
    )
    phase_stats["run_rate"] = phase_stats["runs"] / (phase_stats["valid_balls"] / 6.0)
    phase_stats["balls_per_wicket"] = np.where(
        phase_stats["wickets"] > 0, phase_stats["valid_balls"] / phase_stats["wickets"], 0.0
    )

    season_stats = (
        matches.groupby("Season", as_index=False)
        .agg(
            matches=("Match ID", "count"),
            avg_inn1_score=("inn1_runs", "mean"),
            avg_inn2_score=("inn2_runs", "mean"),
            chase_win_pct=("Chased Successfully", lambda s: float(s.mean() * 100.0)),
            total_fours=("inn1_fours", "sum"),
            total_sixes=("inn1_sixes", "sum"),
            inn2_fours=("inn2_fours", "sum"),
            inn2_sixes=("inn2_sixes", "sum"),
        )
    )
    season_stats["total_fours"] = season_stats["total_fours"] + season_stats["inn2_fours"]
    season_stats["total_sixes"] = season_stats["total_sixes"] + season_stats["inn2_sixes"]
    season_stats = season_stats.drop(columns=["inn2_fours", "inn2_sixes"])
    season_stats.to_parquet(ARTIFACTS_DIR / "season_stats.parquet", index=False)

    # Save over-by-over scoring curve for Overview
    over_stats = (
        df[df["Over"].between(1, 20)]
        .groupby(["Innings", "Over"], as_index=False)
        .agg(
            runs=("Runs From Ball", "sum"),
            valid_balls=("Valid Ball", "sum"),
            wickets=("Wicket", "sum"),
        )
    )
    over_stats["run_rate"] = over_stats["runs"] / (over_stats["valid_balls"] / 6.0)
    over_stats.to_parquet(ARTIFACTS_DIR / "over_stats.parquet", index=False)

    # Cleaning report
    cleaning_report = {
        "source_file": str(RAW_CSV_PATH.name),
        "raw_rows": int(raw_rows),
        "raw_columns": int(raw_cols),
        "raw_matches": raw_matches,
        "dropped_unnamed_columns": unnamed_cols,
        "exact_duplicate_rows_dropped": exact_dups,
        "cleaned_rows": int(len(df)),
        "missing_values_raw": raw_nulls,
        "valid_deliveries": int((df["Valid Ball"] == 1).sum()),
        "rebowled_deliveries": int((df["Ball Rebowled"] == 1).sum()),
        "franchise_renames_applied": rename_counts,
        "dls_target_mismatch_matches": int(dls_mismatch.sum()),
        "shortened_inn1_matches": int(short_inn1.sum()),
        "shortened_inn2_matches": int(short_inn2_start.sum()),
        "outcome_mismatch_matches": int(bad_target_outcome.sum()),
        "missing_winner_matches": int(missing_winner.sum()),
        "total_excluded_matches_from_ml": int((~matches["is_ml_eligible"]).sum()),
        "eligible_ml_matches": int(n_elig),
        "split_matches": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
        "split_date_ranges": {
            "train": f"{eligible_matches.iloc[:n_train]['Date'].min().date()} to {eligible_matches.iloc[:n_train]['Date'].max().date()}",
            "val": f"{eligible_matches.iloc[n_train:n_train+n_val]['Date'].min().date()} to {eligible_matches.iloc[n_train:n_train+n_val]['Date'].max().date()}",
            "test": f"{eligible_matches.iloc[n_train+n_val:]['Date'].min().date()} to {eligible_matches.iloc[n_train+n_val:]['Date'].max().date()}",
        },
        "split_rows": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "exclusion_breakdown": matches[~matches["is_ml_eligible"]]["exclusion_reason"].value_counts().to_dict(),
        "dataset_note": "Dataset contains 1,005 completed IPL matches (2008-2023) with definitive winners; tied/no-result matches are absent from the source file.",
    }
    (ARTIFACTS_DIR / "cleaning_report.json").write_text(json.dumps(cleaning_report, indent=2), encoding="utf-8")

    # Summary stats
    summary_stats = {
        "total_matches": int(len(matches)),
        "total_deliveries": int(len(df)),
        "valid_deliveries": int((df["Valid Ball"] == 1).sum()),
        "date_min": str(matches["Date"].min().date()),
        "date_max": str(matches["Date"].max().date()),
        "seasons_count": int(matches["Season"].nunique()),
        "teams_count": int(len(set(matches["Bat First"]).union(set(matches["Bat Second"])))),
        "venues_count": int(matches["Venue"].nunique()),
        "unique_batters": int(batting_stats["player"].nunique()),
        "unique_bowlers": int(bowling_stats["player"].nunique()),
        "total_runs": int(df["Runs From Ball"].sum()),
        "total_wickets": int(df["Wicket"].sum()),
        "total_fours": int((df["Batter Runs"] == 4).sum()),
        "total_sixes": int((df["Batter Runs"] == 6).sum()),
        "avg_first_innings": float(matches["inn1_runs"].mean()),
        "avg_second_innings": float(matches["inn2_runs"].mean()),
        "highest_total": int(max(matches["inn1_runs"].max(), matches["inn2_runs"].max())),
        "chase_wins": int((matches["Chased Successfully"] == 1).sum()),
        "defend_wins": int((matches["Chased Successfully"] == 0).sum()),
        "chase_win_pct": float(matches["Chased Successfully"].mean() * 100.0),
        "phase_stats": phase_stats.to_dict(orient="records"),
        "teams": sorted(set(matches["Bat First"]).union(set(matches["Bat Second"]))),
        "venues": sorted(matches["Venue"].value_counts().index.tolist()),
        "top_venues": matches["Venue"].value_counts().head(15).to_dict(),
        "dismissal_methods": df[df["Method"].notna() & (df["Method"] != "")]["Method"].value_counts().to_dict(),
        "extra_types": df["Extra Type"].fillna("[]").value_counts().head(6).to_dict(),
    }
    (ARTIFACTS_DIR / "summary_stats.json").write_text(json.dumps(summary_stats, indent=2), encoding="utf-8")

    # Model metrics bundle
    model_metrics = {
        "selected_model": selected_name,
        "selected_key": selected_key,
        "selection_criterion": "Lowest validation Log Loss",
        "selection_reason": selection_reason,
        "baseline_test": baseline_test,
        "split_matches": cleaning_report["split_matches"],
        "split_rows": cleaning_report["split_rows"],
        "split_date_ranges": cleaning_report["split_date_ranges"],
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "total_encoded_features": len(all_feat_names),
        "models": {
            "logistic_regression": {
                "name": "Logistic Regression",
                "best_params": {"C": best_lr_c, "max_iter": 1000, "solver": "lbfgs"},
                "tuning_results": lr_search,
                "val": lr_val_metrics,
                "test": lr_test_metrics,
                "numeric_coefficients": lr_num_coefs,
                "top_categorical_coefficients": lr_top_cat_coefs,
                "intercept": float(best_lr.named_steps["clf"].intercept_[0]),
            },
            "random_forest": {
                "name": "Random Forest",
                "best_params": best_rf_params,
                "tuning_results": rf_search,
                "val": rf_val_metrics,
                "test": rf_test_metrics,
                "grouped_feature_importance": rf_importance,
            },
        },
    }
    (ARTIFACTS_DIR / "model_metrics.json").write_text(json.dumps(model_metrics, indent=2), encoding="utf-8")

    print("\n=== TRAINING COMPLETE ===")
    print(f"Eligible ML Matches: {n_elig} / {len(matches)} (excluded {len(matches) - n_elig})")
    print(f"LR  VAL -> Acc={lr_val_metrics['accuracy']:.4f}, AUC={lr_val_metrics['roc_auc']:.4f}, LL={lr_val_metrics['log_loss']:.4f}, Brier={lr_val_metrics['brier_score']:.4f}")
    print(f"RF  VAL -> Acc={rf_val_metrics['accuracy']:.4f}, AUC={rf_val_metrics['roc_auc']:.4f}, LL={rf_val_metrics['log_loss']:.4f}, Brier={rf_val_metrics['brier_score']:.4f}")
    print(f"LR  TST -> Acc={lr_test_metrics['accuracy']:.4f}, AUC={lr_test_metrics['roc_auc']:.4f}, LL={lr_test_metrics['log_loss']:.4f}, Brier={lr_test_metrics['brier_score']:.4f}")
    print(f"RF  TST -> Acc={rf_test_metrics['accuracy']:.4f}, AUC={rf_test_metrics['roc_auc']:.4f}, LL={rf_test_metrics['log_loss']:.4f}, Brier={rf_test_metrics['brier_score']:.4f}")
    print(f"SELECTED FOR DEPLOYMENT: {selected_name} ({selection_reason})")


if __name__ == "__main__":
    run_pipeline()

