"""Page 5: Data Science & Model Lab — CRISP-DM, profiling, cleaning, features, evaluation, calibration."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import COLORS, FEATURE_LABELS
from src.data_loader import load_cleaning_report, load_model_metrics, load_summary_stats
from src.ui_components import (
    apply_plotly_theme,
    render_insight_card,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)


def render() -> None:
    clean = load_cleaning_report()
    metrics = load_model_metrics()
    stats = load_summary_stats()

    lr = metrics["models"]["logistic_regression"]
    rf = metrics["models"]["random_forest"]

    render_page_header(
        eyebrow="Academic & ML Methodology",
        title="Data Science & Model Lab",
        subtitle="CRISP-DM lifecycle, data quality audit, leakage-free chronological partitioning, and rigorous model evaluation.",
        badge_label="Selected Model",
        badge_value=metrics["selected_model"],
    )

    tab_data, tab_eval, tab_feat, tab_crisp = st.tabs(
        ["Dataset & Cleaning", "Model Evaluation & Curves", "Feature Engineering & Drivers", "CRISP-DM Framework"]
    )

    # ---------------- TAB 1: DATASET & CLEANING ----------------
    with tab_data:
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card("Raw Rows", f"{clean['raw_rows']:,}", f"{clean['raw_columns']} columns", "teal")
        with k2:
            render_kpi_card("Exact Dups Dropped", f"{clean['exact_duplicate_rows_dropped']:,}", "No leakage rows", "gold")
        with k3:
            render_kpi_card("Rebowled Extras", f"{clean['rebowled_deliveries']:,}", "Wides / No-Balls preserved", "neutral")
        with k4:
            render_kpi_card("Eligible ML Matches", f"{clean['eligible_ml_matches']:,}", f"{clean['total_excluded_matches_from_ml']} excluded (DLS/short)", "teal")
        with k5:
            render_kpi_card("Encoded Features", f"{metrics['total_encoded_features']}", f"{len(metrics['numeric_features'])} num + 3 cat", "gold")

        c1, c2 = st.columns(2)
        with c1:
            render_section_heading("Chronological Match-Level Split (Zero Leakage)")
            split_df = pd.DataFrame(
                [
                    {
                        "Partition": "Train (70%)",
                        "Matches": clean["split_matches"]["train"],
                        "2nd-Inn Rows": clean["split_rows"]["train"],
                        "Date Range": clean["split_date_ranges"]["train"],
                    },
                    {
                        "Partition": "Validation (15%)",
                        "Matches": clean["split_matches"]["val"],
                        "2nd-Inn Rows": clean["split_rows"]["val"],
                        "Date Range": clean["split_date_ranges"]["val"],
                    },
                    {
                        "Partition": "Test (15% Held-Out)",
                        "Matches": clean["split_matches"]["test"],
                        "2nd-Inn Rows": clean["split_rows"]["test"],
                        "Date Range": clean["split_date_ranges"]["test"],
                    },
                ]
            )
            st.dataframe(split_df, use_container_width=True, hide_index=True)

            render_section_heading("Franchise Rename Normalizations")
            ren_df = pd.DataFrame(
                [{"Mapping": k, "Record References Updated": v} for k, v in clean["franchise_renames_applied"].items()]
            )
            st.dataframe(ren_df, use_container_width=True, hide_index=True)

        with c2:
            render_section_heading("Missing Values Audit (Raw Source)")
            miss_df = pd.DataFrame(
                [{"Column": k, "Missing Count": v, "Meaning": "Not applicable (non-wicket / 1st inn)"} for k, v in clean["missing_values_raw"].items()]
            )
            st.dataframe(miss_df, use_container_width=True, hide_index=True)

            render_section_heading("Matches Excluded from Binary ML Pipeline")
            excl_df = pd.DataFrame(
                [{"Exclusion Reason": k, "Matches": v} for k, v in clean["exclusion_breakdown"].items()]
            )
            st.dataframe(excl_df, use_container_width=True, hide_index=True)

        st.caption(clean["dataset_note"])

    # ---------------- TAB 2: MODEL EVALUATION ----------------
    with tab_eval:
        render_insight_card(
            f"Deployment Model Decision: {metrics['selected_model']}",
            f"Criterion: {metrics['selection_criterion']}. {metrics['selection_reason']}",
            "teal",
        )

        # Validation & Test Comparison Table
        render_section_heading("Performance Comparison (Validation vs Held-Out Test)")
        rows = []
        for m in [lr, rf]:
            for split_lbl, key in [("Validation", "val"), ("Test (Held-Out)", "test")]:
                d = m[key]
                rows.append(
                    {
                        "Model": m["name"],
                        "Split": split_lbl,
                        "Accuracy": round(d["accuracy"], 4),
                        "Precision": round(d["precision"], 4),
                        "Recall": round(d["recall"], 4),
                        "F1-Score": round(d["f1"], 4),
                        "ROC-AUC": round(d["roc_auc"], 4),
                        "Log Loss": round(d["log_loss"], 4),
                        "Brier Score": round(d["brier_score"], 4),
                    }
                )
        rows.append(
            {
                "Model": "Majority Baseline (Prior)",
                "Split": "Test (Held-Out)",
                "Accuracy": round(metrics["baseline_test"]["accuracy"], 4),
                "Precision": None,
                "Recall": None,
                "F1-Score": None,
                "ROC-AUC": 0.5000,
                "Log Loss": round(metrics["baseline_test"]["log_loss"], 4),
                "Brier Score": round(metrics["baseline_test"]["brier_score"], 4),
            }
        )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # ROC Curve + Calibration Plot
        c1, c2 = st.columns(2)
        with c1:
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=lr["test"]["roc_curve"]["fpr"],
                    y=lr["test"]["roc_curve"]["tpr"],
                    name=f"Logistic Regression (AUC={lr['test']['roc_auc']:.4f})",
                    mode="lines",
                    line=dict(color=COLORS["teal"], width=2.5),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=rf["test"]["roc_curve"]["fpr"],
                    y=rf["test"]["roc_curve"]["tpr"],
                    name=f"Random Forest (AUC={rf['test']['roc_auc']:.4f})",
                    mode="lines",
                    line=dict(color=COLORS["gold"], width=2.5),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    name="Random Chance (0.5000)",
                    mode="lines",
                    line=dict(color=COLORS["muted"], width=1.2, dash="dash"),
                )
            )
            fig_roc.update_xaxes(title="False Positive Rate")
            fig_roc.update_yaxes(title="True Positive Rate")
            apply_plotly_theme(fig_roc, height=375, title="ROC Curve — Held-Out Test Set")
            fig_roc.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.04, xanchor="right", x=0.98, bgcolor="rgba(19,30,48,0.82)"))
            st.plotly_chart(fig_roc, use_container_width=True, config={"displayModeBar": False})

        with c2:
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    name="Perfect Calibration",
                    mode="lines",
                    line=dict(color=COLORS["muted"], width=1.2, dash="dash"),
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=lr["test"]["calibration_curve"]["prob_pred"],
                    y=lr["test"]["calibration_curve"]["prob_true"],
                    name=f"Logistic Regression (Brier={lr['test']['brier_score']:.4f})",
                    mode="lines+markers",
                    line=dict(color=COLORS["teal"], width=2.5),
                    marker=dict(size=7),
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=rf["test"]["calibration_curve"]["prob_pred"],
                    y=rf["test"]["calibration_curve"]["prob_true"],
                    name=f"Random Forest (Brier={rf['test']['brier_score']:.4f})",
                    mode="lines+markers",
                    line=dict(color=COLORS["gold"], width=2.5),
                    marker=dict(size=7),
                )
            )
            fig_cal.update_xaxes(title="Mean Predicted Probability", range=[0, 1])
            fig_cal.update_yaxes(title="Observed Win Fraction", range=[0, 1])
            apply_plotly_theme(fig_cal, height=375, title="Calibration Curve (Reliability Diagram — Test Set)")
            fig_cal.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.04, xanchor="right", x=0.98, bgcolor="rgba(19,30,48,0.82)"))
            st.plotly_chart(fig_cal, use_container_width=True, config={"displayModeBar": False})

        # Confusion Matrices side-by-side
        render_section_heading("Confusion Matrices — Held-Out Test Set")
        cm1, cm2 = st.columns(2)

        def _plot_cm(cm_vals, title):
            fig = go.Figure(
                go.Heatmap(
                    z=cm_vals,
                    x=["Pred: Defend (0)", "Pred: Chase (1)"],
                    y=["Actual: Defend (0)", "Actual: Chase (1)"],
                    text=[[f"{v:,}" for v in row] for row in cm_vals],
                    texttemplate="%{text}",
                    textfont=dict(size=15, color=COLORS["text"]),
                    colorscale=[[0, COLORS["elevated"]], [1, COLORS["teal"]]],
                    showscale=False,
                )
            )
            fig.update_yaxes(autorange="reversed")
            apply_plotly_theme(fig, height=270, title=title)
            return fig

        with cm1:
            st.plotly_chart(_plot_cm(lr["test"]["confusion_matrix"], "Logistic Regression"), use_container_width=True, config={"displayModeBar": False})
        with cm2:
            st.plotly_chart(_plot_cm(rf["test"]["confusion_matrix"], "Random Forest"), use_container_width=True, config={"displayModeBar": False})

        # Hyperparameter Tuning Results
        render_section_heading("Hyperparameter Optimisation Logs (Validation Log Loss)")
        h1, h2 = st.columns(2)
        with h1:
            st.markdown("**Logistic Regression (`C` grid)**")
            st.dataframe(pd.DataFrame(lr["tuning_results"]), use_container_width=True, hide_index=True)
        with h2:
            st.markdown("**Random Forest (`max_depth` × `min_samples_leaf`)**")
            st.dataframe(pd.DataFrame(rf["tuning_results"]), use_container_width=True, hide_index=True)

    # ---------------- TAB 3: FEATURES & DRIVERS ----------------
    with tab_feat:
        c1, c2 = st.columns(2)
        with c1:
            coefs = sorted(lr["numeric_coefficients"], key=lambda d: abs(d["coef"]))
            fig_c = go.Figure(
                go.Bar(
                    y=[d["label"] for d in coefs],
                    x=[d["coef"] for d in coefs],
                    orientation="h",
                    marker_color=[COLORS["teal"] if d["coef"] >= 0 else COLORS["gold"] for d in coefs],
                    text=[f"{d['coef']:+.3f}" for d in coefs],
                    textposition="outside",
                    textfont=dict(size=10, color=COLORS["text"]),
                )
            )
            fig_c.add_vline(x=0, line_color=COLORS["muted"], line_width=1)
            max_c = max(abs(d["coef"]) for d in coefs)
            fig_c.update_xaxes(title="Standardized Coefficient (Log-Odds)", range=[-max_c * 1.32, max_c * 1.32])
            apply_plotly_theme(fig_c, height=380, title="Logistic Regression Numeric Coefficients")
            st.plotly_chart(fig_c, use_container_width=True, config={"displayModeBar": False})

        with c2:
            imp = list(reversed(rf["grouped_feature_importance"][:12]))
            fig_i = go.Figure(
                go.Bar(
                    y=[d["feature"] for d in imp],
                    x=[d["importance"] for d in imp],
                    orientation="h",
                    marker_color=COLORS["teal"],
                    text=[f"{d['importance']*100:.1f}%" for d in imp],
                    textposition="outside",
                    textfont=dict(size=10, color=COLORS["text"]),
                )
            )
            max_i = max(d["importance"] for d in imp)
            fig_i.update_xaxes(title="Grouped Gini Importance", range=[0, max_i * 1.25])
            apply_plotly_theme(fig_i, height=380, title="Random Forest Feature Importance")
            st.plotly_chart(fig_i, use_container_width=True, config={"displayModeBar": False})

        render_section_heading("Engineered Match-State Feature Definitions")
        feat_defs = pd.DataFrame(
            [
                {"Feature": FEATURE_LABELS["runs_required"], "Formula": "Target − Current Score", "Leakage Safe": "Yes"},
                {"Feature": FEATURE_LABELS["balls_remaining"], "Formula": "120 − Legal Balls Bowled", "Leakage Safe": "Yes"},
                {"Feature": FEATURE_LABELS["wickets_remaining"], "Formula": "10 − Wickets Lost", "Leakage Safe": "Yes"},
                {"Feature": FEATURE_LABELS["current_run_rate"], "Formula": "Runs / (Balls Bowled / 6)", "Leakage Safe": "Yes"},
                {"Feature": FEATURE_LABELS["required_run_rate"], "Formula": "Clip(Runs Req / (Balls Rem / 6), 0, 36)", "Leakage Safe": "Yes"},
                {"Feature": FEATURE_LABELS["run_rate_diff"], "Formula": "CRR − RRR", "Leakage Safe": "Yes"},
                {"Feature": FEATURE_LABELS["wickets_x_balls"], "Formula": "Wickets in Hand × Balls Remaining", "Leakage Safe": "Yes"},
                {"Feature": FEATURE_LABELS["runs_per_wicket_needed"], "Formula": "Runs Req / max(Wickets in Hand, 1)", "Leakage Safe": "Yes"},
                {"Feature": "Teams & Venue", "Formula": "OneHotEncoder(handle_unknown='ignore')", "Leakage Safe": "Yes (fit on train only)"},
            ]
        )
        st.dataframe(feat_defs, use_container_width=True, hide_index=True)

    # ---------------- TAB 4: CRISP-DM FRAMEWORK ----------------
    with tab_crisp:
        phases = [
            ("1. Business Understanding", "Convert ball-by-ball IPL history into reliable real-time chase win probabilities and team/player scouting intelligence for analysts, fans, and coaches."),
            ("2. Data Understanding", f"Profiled {clean['raw_rows']:,} deliveries across {stats['total_matches']:,} completed matches (2008–2023), {stats['teams_count']} franchises (renames unified), and {stats['venues_count']} venues."),
            ("3. Data Preparation", f"Removed {clean['exact_duplicate_rows_dropped']} exact duplicates, unified franchise renames, preserved rebowled extras for accurate counts, and excluded {clean['total_excluded_matches_from_ml']} DLS/shortened matches from the binary ML pipeline."),
            ("4. Modeling", "Engineered 10 strictly causal numeric match-state features plus One-Hot team/venue encodings. Partitioned chronologically by Match ID (70/15/15). Tuned Logistic Regression and Random Forest on validation Log Loss."),
            ("5. Evaluation", f"Assessed Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss, Brier Score, Confusion Matrices, and Calibration Curves on untouched test matches ({clean['split_date_ranges']['test']}). Selected {metrics['selected_model']}."),
            ("6. Deployment", "Persisted models via Joblib and deployed a 5-page dark-navy Streamlit dashboard featuring an interactive Match Simulator with real-time What-If controls and Logistic Regression log-odds explanations."),
        ]
        cols = st.columns(2)
        for idx, (title, body) in enumerate(phases):
            with cols[idx % 2]:
                render_insight_card(title, body, "teal" if idx % 2 == 0 else "gold")

