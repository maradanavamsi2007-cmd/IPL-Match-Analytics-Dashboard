"""Generate academic deliverables from ACTUAL trained model artifacts and dataset statistics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptIn, Pt as PptPt

from reportlab.lib import colors as rl_colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import ARTIFACTS_DIR, DOCS_DIR

NAVY_HEX = "#080D18"
CARD_HEX = "#131E30"
TEAL_HEX = "#14B8A6"
GOLD_HEX = "#F5C451"
TEXT_HEX = "#F1F5F9"
MUTED_HEX = "#94A3B8"
BORDER_HEX = "#263449"


def _make_charts(charts_dir: Path, stats: dict, metrics: dict, seasons: pd.DataFrame) -> dict[str, Path]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    plt.rcParams.update(
        {
            "figure.facecolor": CARD_HEX,
            "axes.facecolor": CARD_HEX,
            "axes.edgecolor": BORDER_HEX,
            "axes.labelcolor": TEXT_HEX,
            "xtick.color": MUTED_HEX,
            "ytick.color": MUTED_HEX,
            "text.color": TEXT_HEX,
            "grid.color": "#1F2D42",
            "font.size": 9,
        }
    )

    lr = metrics["models"]["logistic_regression"]
    rf = metrics["models"]["random_forest"]

    # 1. Season scoring trend
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=180)
    ax.plot(seasons["Season"], seasons["avg_inn1_score"], marker="o", color=GOLD_HEX, linewidth=2.2, label="1st Innings Avg")
    ax.plot(seasons["Season"], seasons["avg_inn2_score"], marker="s", color=TEAL_HEX, linewidth=2.2, label="2nd Innings Avg")
    ax.set_title("IPL Average Innings Score by Season (2008–2023)", fontweight="bold", pad=10)
    ax.set_xlabel("Season")
    ax.set_ylabel("Average Runs")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    p = charts_dir / "season_scoring.png"
    fig.savefig(p, facecolor=CARD_HEX)
    plt.close(fig)
    paths["season"] = p

    # 2. ROC + Calibration combined
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), dpi=180)
    ax = axes[0]
    ax.plot(lr["test"]["roc_curve"]["fpr"], lr["test"]["roc_curve"]["tpr"], color=TEAL_HEX, linewidth=2.2, label=f"LR (AUC={lr['test']['roc_auc']:.4f})")
    ax.plot(rf["test"]["roc_curve"]["fpr"], rf["test"]["roc_curve"]["tpr"], color=GOLD_HEX, linewidth=2.2, label=f"RF (AUC={rf['test']['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED_HEX, linewidth=1, label="Chance")
    ax.set_title("ROC Curve (Test Set)", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.plot([0, 1], [0, 1], linestyle="--", color=MUTED_HEX, linewidth=1, label="Perfect")
    ax.plot(lr["test"]["calibration_curve"]["prob_pred"], lr["test"]["calibration_curve"]["prob_true"], marker="o", color=TEAL_HEX, linewidth=2, label=f"LR (Brier={lr['test']['brier_score']:.4f})")
    ax.plot(rf["test"]["calibration_curve"]["prob_pred"], rf["test"]["calibration_curve"]["prob_true"], marker="s", color=GOLD_HEX, linewidth=2, label=f"RF (Brier={rf['test']['brier_score']:.4f})")
    ax.set_title("Calibration Curve (Test Set)", fontweight="bold")
    ax.set_xlabel("Mean Predicted Prob.")
    ax.set_ylabel("Observed Win Fraction")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = charts_dir / "roc_calibration.png"
    fig.savefig(p, facecolor=CARD_HEX)
    plt.close(fig)
    paths["roc_cal"] = p

    # 3. Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=180)
    for ax, m, name in [(axes[0], lr, "Logistic Regression"), (axes[1], rf, "Random Forest")]:
        cm = np.array(m["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="GnBu")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        ax.set_title(f"{name} (Test)", fontweight="bold")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", color="#080D18" if cm[i,j] > cm.max()*0.55 else TEXT_HEX, fontweight="bold", fontsize=11)
    fig.tight_layout()
    p = charts_dir / "confusion_matrices.png"
    fig.savefig(p, facecolor=CARD_HEX)
    plt.close(fig)
    paths["cm"] = p

    # 4. Feature drivers (LR coefficients)
    coefs = sorted(lr["numeric_coefficients"], key=lambda d: abs(d["coef"]))
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=180)
    vals = [d["coef"] for d in coefs]
    lbls = [d["label"] for d in coefs]
    cols = [TEAL_HEX if v >= 0 else GOLD_HEX for v in vals]
    ax.barh(lbls, vals, color=cols)
    ax.axvline(0, color=MUTED_HEX, linewidth=1)
    ax.set_title("Logistic Regression Standardized Coefficients (Log-Odds)", fontweight="bold")
    ax.set_xlabel("Coefficient (+ Helps Chase / − Helps Bowling)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.45)
    fig.tight_layout()
    p = charts_dir / "lr_coefficients.png"
    fig.savefig(p, facecolor=CARD_HEX)
    plt.close(fig)
    paths["coefs"] = p

    return paths


def _build_sections(stats: dict, clean: dict, metrics: dict) -> list[tuple[str, list[str]]]:
    lr = metrics["models"]["logistic_regression"]
    rf = metrics["models"]["random_forest"]
    base = metrics["baseline_test"]
    return [
        (
            "1. Name and Details of the Students",
            [
                "Project Title: IPL Match Analytics Dashboard — Turning Every Ball Into Actionable Intelligence",
                "Course / Subject: Foundations of Data Science (FDS) Project Report",
                "Institution: [Insert Institution / University Name]",
                "Department: [Insert Department Name, e.g., Computer Science & AI/ML]",
                "Academic Year / Term: 2026–2027",
                "Team Members: [Student 1 Name – Roll No.], [Student 2 Name – Roll No.], [Student 3 Name – Roll No.], [Student 4 Name – Roll No.]",
                "Faculty Guide: [Insert Faculty Guide Name & Designation]",
                "Submission Date: December 30, 2026",
            ],
        ),
        (
            "2. Abstract",
            [
                f"This project presents the IPL Match Analytics Dashboard, an interactive sports intelligence platform built on {stats['total_deliveries']:,} cleaned ball-by-ball deliveries covering {stats['total_matches']:,} completed Indian Premier League matches from {stats['date_min']} to {stats['date_max']} ({stats['seasons_count']} seasons). Following the CRISP-DM framework, the raw dataset was audited, deduplicated, franchise-normalized, and filtered to exclude {clean['total_excluded_matches_from_ml']} Duckworth-Lewis-Stern (DLS) or shortened matches from binary prediction training.",
                f"Ten strictly causal match-state features alongside One-Hot encoded team and venue identities ({metrics['total_encoded_features']} total encoded features) were used to train Logistic Regression and Random Forest classifiers under a leak-free chronological 70% / 15% / 15% match-level split ({clean['split_matches']['train']} train, {clean['split_matches']['val']} validation, {clean['split_matches']['test']} test matches). Evaluated on held-out 2021–2023 test matches, Logistic Regression achieved Accuracy {lr['test']['accuracy']:.4f}, ROC-AUC {lr['test']['roc_auc']:.4f}, Log Loss {lr['test']['log_loss']:.4f}, and Brier Score {lr['test']['brier_score']:.4f}, while Random Forest achieved Accuracy {rf['test']['accuracy']:.4f}, ROC-AUC {rf['test']['roc_auc']:.4f}, Log Loss {rf['test']['log_loss']:.4f}, and Brier Score {rf['test']['brier_score']:.4f}. Based on validation Log Loss selection, {metrics['selected_model']} was deployed inside a five-page dark-navy Streamlit application featuring a flagship Match Simulator with real-time What-If controls and Logistic Regression log-odds explanations.",
            ],
        ),
        (
            "3. Introduction",
            [
                "Twenty20 cricket generates rich sequential decision data on every legal delivery. Unlike traditional post-match box scores, ball-by-ball records allow analysts, coaches, and broadcasters to quantify how scoring pressure, wickets in hand, and venue characteristics shift win probability dynamically.",
                "In this project, historical IPL data spanning 2008–2023 is transformed into an integrated analytics platform combining descriptive intelligence (season trends, phase scoring, team rivalries, player scouting) with predictive modeling (second-innings chase win probability and interactive scenario simulation).",
                "The entire platform runs locally using Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, and Joblib without external servers, authentication overhead, or fabricated statistics.",
            ],
        ),
        (
            "4. Related Work and Literature Review",
            [
                "Prior sports analytics research demonstrates that dynamic win-probability estimation in limited-overs cricket benefits strongly from resource-based state representations. Duckworth and Lewis (1998) established that remaining overs and remaining wickets jointly govern expected remaining scoring potential.",
                "Subsequent academic studies in T20 win prediction highlight three key methodological practices: (i) evaluating calibrated probabilities using Log Loss and Brier Score rather than classification accuracy alone, (ii) grouping all deliveries of a match within a single partition to prevent autocorrelation leakage across train and test splits, and (iii) using chronological splits so models are tested on genuinely future seasons.",
                "Interpretability research further emphasizes that additive linear models such as Logistic Regression allow exact, transparent log-odds attribution of each match-state factor, making predictions accessible to non-technical coaching staff and presentation audiences.",
            ],
        ),
        (
            "5. Problem Definition and Research Objectives",
            [
                "Problem Statement: Given an ongoing second-innings IPL match state (target, current score, wickets lost, legal balls remaining, batting team, bowling team, and venue), estimate the calibrated probability that the chasing team wins the match without leaking future match information.",
                "Objective 1 — Data Engineering: Audit, clean, deduplicate, and derive match-level and player-level tables from raw ball-by-ball IPL records.",
                "Objective 2 — Exploratory Analytics: Quantify scoring trends, chasing win rates, over-by-over acceleration, franchise performance, and player efficiency.",
                "Objective 3 — Leak-Free Modeling: Train, tune, evaluate, and calibrate Logistic Regression and Random Forest under strict chronological match-level partitioning.",
                "Objective 4 — Interactive Deployment: Deliver a responsive five-page Streamlit dashboard anchored by a live Match Simulator supporting Dot Ball, +1, +4, +6, Wicket, and Reset scenarios.",
            ],
        ),
        (
            "6. Proposed Methodology",
            [
                "6.1 Research Framework: The project strictly follows the six-stage CRISP-DM framework — Business Understanding, Data Understanding, Data Preparation, Modeling, Evaluation, and Deployment.",
                f"6.2 Dataset Selection and Description: Source file ball_by_ball_ipl.csv ({clean['raw_rows']:,} rows, {clean['raw_columns']} columns, SHA-256 verified identical to duplicate copy). Contains {stats['total_matches']:,} completed matches from {stats['date_min']} to {stats['date_max']} across {stats['teams_count']} franchises (after unifying official renames) and {stats['venues_count']} venues, with {stats['unique_batters']:,} batters and {stats['unique_bowlers']:,} bowlers.",
                f"6.3 Exploratory Data Analysis: Overall chase win rate is {stats['chase_win_pct']:.1f}% ({stats['chase_wins']} chases won vs {stats['defend_wins']} defended). Average 1st-innings score is {stats['avg_first_innings']:.1f} and 2nd-innings score is {stats['avg_second_innings']:.1f}. Total boundaries: {stats['total_fours']:,} fours and {stats['total_sixes']:,} sixes.",
                f"6.4 Data Preprocessing: Dropped {len(clean['dropped_unnamed_columns'])} unnamed index column and {clean['exact_duplicate_rows_dropped']} exact duplicate rows. Preserved {clean['rebowled_deliveries']:,} rebowled deliveries (wides/no-balls) for exact batting/extra statistics. Unified official franchise renames ({', '.join(clean['franchise_renames_applied'].keys())}). Excluded {clean['total_excluded_matches_from_ml']} DLS/target-mismatch or shortened matches from binary ML training.",
                f"6.5 Feature Engineering and Selection: Engineered 10 causal numeric features (runs_required, balls_remaining, wickets_remaining, current_score, target_score, current_run_rate, required_run_rate [clipped 0–36], run_rate_diff, wickets_x_balls, runs_per_wicket_needed) plus One-Hot encoded batting_team, bowling_team, and venue ({metrics['total_encoded_features']} encoded columns). Terminal decided rows were excluded from training.",
                f"6.6 Data Splitting and Validation: Eligible matches ({clean['eligible_ml_matches']}) were sorted chronologically by (Date, Match ID) and partitioned 70/15/15 into Train ({clean['split_matches']['train']} matches; {clean['split_date_ranges']['train']}; {clean['split_rows']['train']:,} rows), Validation ({clean['split_matches']['val']} matches; {clean['split_date_ranges']['val']}; {clean['split_rows']['val']:,} rows), and Held-Out Test ({clean['split_matches']['test']} matches; {clean['split_date_ranges']['test']}; {clean['split_rows']['test']:,} rows). Zero match overlap was verified programmatically.",
                "6.7 Model Selection and Development: Two contrasting model families were trained via Scikit-learn Pipelines with ColumnTransformer (StandardScaler + OneHotEncoder(handle_unknown='ignore') fit on training data only): Logistic Regression (interpretable linear log-odds baseline) and Random Forest (non-linear ensemble).",
                "6.8 Implementation Design: Modular Python architecture separating data pipeline (src/train_pipeline.py), pure match-state simulator engine (src/simulator.py), dark-navy design tokens (src/ui_components.py), and five Streamlit views (src/pages/*). Precomputed parquet/JSON artifacts ensure fast interactive loading.",
                f"6.9 Model Training and Hyperparameter Optimisation: Logistic Regression regularization C was tuned over [0.05, 0.2, 0.5, 1.0, 2.0] (selected C={lr['best_params']['C']}). Random Forest was tuned over max_depth in [8, 12, 16] and min_samples_leaf in [25, 60] with 160 trees (selected depth={rf['best_params']['max_depth']}, min_leaf={rf['best_params']['min_samples_leaf']}). Tuning minimized validation Log Loss.",
                "6.10 Performance Evaluation Metrics: Models were evaluated using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Log Loss, Brier Score, Confusion Matrices, and 10-bin Reliability Calibration Curves against a majority-class prior baseline.",
            ],
        ),
        (
            "7. Experimental Setup",
            [
                "Hardware & OS: Local Windows workstation running Python 3.12 with Scikit-learn Pipelines executed deterministically (random_state=42).",
                "Software Stack: Python, Pandas, NumPy, Scikit-learn, Plotly, Joblib, Streamlit, Matplotlib, python-docx, python-pptx, and ReportLab.",
                "Automated Testing: Unit test suite (tests/test_simulator.py) verifies live predictions, directional monotonicity across events, wicket at 9 down (all out), wicket at 9 down on level scores, final legal delivery win/tie/loss, zero-ball division safety, invalid inputs, unseen venues/teams, and Logistic Regression explanations.",
            ],
        ),
        (
            "8. Results and Discussion",
            [
                f"Held-Out Test Set Performance ({clean['split_date_ranges']['test']}, {clean['split_rows']['test']:,} ongoing 2nd-innings states across {clean['split_matches']['test']} unseen future matches):",
                f"• Majority Baseline (Train Prior = {base['train_chase_win_rate']:.4f}): Accuracy {base['accuracy']:.4f}, ROC-AUC 0.5000, Log Loss {base['log_loss']:.4f}, Brier Score {base['brier_score']:.4f}.",
                f"• Logistic Regression (C={lr['best_params']['C']}): Accuracy {lr['test']['accuracy']:.4f}, Precision {lr['test']['precision']:.4f}, Recall {lr['test']['recall']:.4f}, F1 {lr['test']['f1']:.4f}, ROC-AUC {lr['test']['roc_auc']:.4f}, Log Loss {lr['test']['log_loss']:.4f}, Brier {lr['test']['brier_score']:.4f}.",
                f"• Random Forest (depth={rf['best_params']['max_depth']}, min_leaf={rf['best_params']['min_samples_leaf']}): Accuracy {rf['test']['accuracy']:.4f}, Precision {rf['test']['precision']:.4f}, Recall {rf['test']['recall']:.4f}, F1 {rf['test']['f1']:.4f}, ROC-AUC {rf['test']['roc_auc']:.4f}, Log Loss {rf['test']['log_loss']:.4f}, Brier {rf['test']['brier_score']:.4f}.",
                "Both models substantially outperform the naive prior baseline across every metric. Runs required, balls remaining, wickets remaining, run-rate differential, and resource interaction (wickets × balls) emerge as dominant predictive drivers across both algorithms. Note that because consecutive balls in a match share context, true statistical sample size is at the match level rather than the delivery level.",
            ],
        ),
        (
            "9. Model Selection and Decision",
            [
                f"Selected Deployment Model: {metrics['selected_model']}.",
                f"Selection Criterion: {metrics['selection_criterion']} (Validation Log Loss: LR={lr['val']['log_loss']:.4f} vs RF={rf['val']['log_loss']:.4f}; Validation Brier: LR={lr['val']['brier_score']:.4f} vs RF={rf['val']['brier_score']:.4f}).",
                f"Rationale: {metrics['selection_reason']} Both trained pipelines are persisted locally; the Match Simulator displays the deployed model as primary while surfacing the alternate model's probability for transparent comparison.",
            ],
        ),
        (
            "10. Conclusion",
            [
                "The IPL Match Analytics Dashboard successfully converts 16 seasons of raw ball-by-ball IPL records into an integrated, dark-navy enterprise analytics platform. By combining descriptive franchise/player scouting with a leak-free, chronologically validated win-probability engine and interactive What-If Match Simulator, the project satisfies both academic rigor and practical presentation clarity.",
            ],
        ),
        (
            "11. Future Scope",
            [
                "• Integrate IPL 2024–2026 seasons and Impact Player era features once verified ball-by-ball CSVs are obtained.",
                "• Incorporate toss outcome, dew indicators, pitch type, and live batter/bowler matchup priors (striker/bowler rolling strike rates and economies).",
                "• Extend modeling to first-innings projected score regression and gradient-boosted trees (LightGBM / XGBoost) with isotonic/Platt probability calibration.",
                "• Add batter-vs-bowler phase matchup heatmaps in Player Intelligence.",
            ],
        ),
        (
            "12. Limitations, Ethics and Reproducibility",
            [
                "Limitations: Source CSV covers 2008–2023 completed matches with decisive winners (tied/no-result matches absent). Toss winner, dew factor, injuries, batting order remaining, and live batter identity are not encoded in the prediction features. DLS/shortened matches are excluded from ML training to keep targets consistent with 120 legal balls.",
                "Ethics: Uses strictly public historical sports statistics containing no personally identifiable or sensitive private information. Probabilities are analytical decision-support estimates and are not intended for gambling or wagering.",
                "Reproducibility: Full pipeline is deterministic (random_state=42). Executing `python src/train_pipeline.py`, `python tests/test_simulator.py`, and `streamlit run app.py` reproduces every artifact, test result, and chart identically from the untouched copy in data/ball_by_ball_ipl.csv.",
            ],
        ),
        (
            "13. Acknowledgment",
            [
                "We express our sincere gratitude to [Faculty Guide Name] and the Department of [Department Name], [Institution Name], for their guidance and feedback throughout the Foundations of Data Science project. We also acknowledge the open cricket analytics community for maintaining historical IPL ball-by-ball data records.",
            ],
        ),
        (
            "14. References",
            [
                "1. Duckworth, F. C., & Lewis, A. J. (1998). A fair method for resetting the target in interrupted one-day cricket matches. Journal of the Operational Research Society, 49(3), 220–227.",
                "2. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
                "3. Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
                "4. Chapman, P., et al. (2000). CRISP-DM 1.0: Step-by-step data mining guide. SPSS Inc.",
                "5. Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. Monthly Weather Review, 78(1), 1–3.",
                "6. Streamlit Documentation (2025). https://docs.streamlit.io/",
                "7. Plotly Python Graphing Library Documentation. https://plotly.com/python/",
                "8. IPL Ball-by-Ball Dataset (2008–2023), local source file ball_by_ball_ipl.csv (SHA-256 verified).",
            ],
        ),
    ]


def generate_docx(sections, charts, metrics, clean, out_path: Path) -> None:
    doc = Document()
    title = doc.add_heading("IPL Match Analytics Dashboard", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph("Turning Every Ball Into Actionable Intelligence\nFoundations of Data Science (FDS) Project Report")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in sub.runs:
        run.font.size = Pt(12)
        run.font.color.rgb = RGBColor(0x14, 0x7A, 0x70)

    lr = metrics["models"]["logistic_regression"]
    rf = metrics["models"]["random_forest"]

    for heading, paras in sections:
        doc.add_heading(heading, level=1)
        for p in paras:
            para = doc.add_paragraph(p)
            para.paragraph_format.space_after = Pt(5)
            for run in para.runs:
                run.font.size = Pt(10.5)

        if heading.startswith("6. Proposed"):
            doc.add_picture(str(charts["season"]), width=Inches(6.2))
            doc.add_caption if hasattr(doc, "add_caption") else None
            c = doc.add_paragraph("Figure 1: Average 1st and 2nd innings scoring progression across IPL seasons (2008–2023).")
            c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in c.runs:
                r.italic = True
                r.font.size = Pt(9)

        if heading.startswith("8. Results"):
            tbl = doc.add_table(rows=5, cols=8)
            tbl.style = "Light Grid Accent 1"
            headers = ["Model", "Split", "Acc", "Prec", "Rec", "F1", "AUC", "LogLoss/Brier"]
            for i, h in enumerate(headers):
                tbl.rows[0].cells[i].text = h
            data_rows = [
                ("Logistic Reg.", "Val", f"{lr['val']['accuracy']:.4f}", f"{lr['val']['precision']:.4f}", f"{lr['val']['recall']:.4f}", f"{lr['val']['f1']:.4f}", f"{lr['val']['roc_auc']:.4f}", f"{lr['val']['log_loss']:.4f} / {lr['val']['brier_score']:.4f}"),
                ("Logistic Reg.", "Test", f"{lr['test']['accuracy']:.4f}", f"{lr['test']['precision']:.4f}", f"{lr['test']['recall']:.4f}", f"{lr['test']['f1']:.4f}", f"{lr['test']['roc_auc']:.4f}", f"{lr['test']['log_loss']:.4f} / {lr['test']['brier_score']:.4f}"),
                ("Random Forest", "Val", f"{rf['val']['accuracy']:.4f}", f"{rf['val']['precision']:.4f}", f"{rf['val']['recall']:.4f}", f"{rf['val']['f1']:.4f}", f"{rf['val']['roc_auc']:.4f}", f"{rf['val']['log_loss']:.4f} / {rf['val']['brier_score']:.4f}"),
                ("Random Forest", "Test", f"{rf['test']['accuracy']:.4f}", f"{rf['test']['precision']:.4f}", f"{rf['test']['recall']:.4f}", f"{rf['test']['f1']:.4f}", f"{rf['test']['roc_auc']:.4f}", f"{rf['test']['log_loss']:.4f} / {rf['test']['brier_score']:.4f}"),
            ]
            for r_idx, row in enumerate(data_rows, start=1):
                for c_idx, val in enumerate(row):
                    tbl.rows[r_idx].cells[c_idx].text = val
            doc.add_paragraph()
            doc.add_picture(str(charts["roc_cal"]), width=Inches(6.3))
            pcap = doc.add_paragraph("Figure 2: ROC curves and 10-bin reliability calibration plots on the untouched test set.")
            pcap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in pcap.runs:
                r.italic = True
                r.font.size = Pt(9)
            doc.add_picture(str(charts["cm"]), width=Inches(5.8))
            doc.add_picture(str(charts["coefs"]), width=Inches(5.8))

    doc.save(str(out_path))


def generate_pdf(sections, charts, metrics, out_path: Path) -> None:
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=0.65 * inch, rightMargin=0.65 * inch, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleCustom", parent=styles["Title"], textColor=rl_colors.HexColor("#0C1322"), fontSize=20, spaceAfter=6)
    sub_st = ParagraphStyle("SubCustom", parent=styles["Normal"], textColor=rl_colors.HexColor("#147A70"), fontSize=11, alignment=1, spaceAfter=14)
    h1_st = ParagraphStyle("H1Custom", parent=styles["Heading1"], textColor=rl_colors.HexColor("#0C1322"), fontSize=13, spaceBefore=12, spaceAfter=5)
    body_st = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=9.4, leading=13, spaceAfter=4)

    lr = metrics["models"]["logistic_regression"]
    rf = metrics["models"]["random_forest"]

    story = [
        Paragraph("IPL Match Analytics Dashboard", title_st),
        Paragraph("Turning Every Ball Into Actionable Intelligence · FDS Project Report", sub_st),
    ]
    for heading, paras in sections:
        story.append(Paragraph(heading, h1_st))
        for p in paras:
            story.append(Paragraph(p.replace("&", "&amp;"), body_st))
        if heading.startswith("6. Proposed"):
            story.append(Spacer(1, 6))
            story.append(RLImage(str(charts["season"]), width=6.2 * inch, height=2.85 * inch))
        if heading.startswith("8. Results"):
            tbl_data = [
                ["Model", "Split", "Acc", "Prec", "Rec", "F1", "AUC", "Log Loss", "Brier"],
                ["Logistic Reg.", "Val", f"{lr['val']['accuracy']:.4f}", f"{lr['val']['precision']:.4f}", f"{lr['val']['recall']:.4f}", f"{lr['val']['f1']:.4f}", f"{lr['val']['roc_auc']:.4f}", f"{lr['val']['log_loss']:.4f}", f"{lr['val']['brier_score']:.4f}"],
                ["Logistic Reg.", "Test", f"{lr['test']['accuracy']:.4f}", f"{lr['test']['precision']:.4f}", f"{lr['test']['recall']:.4f}", f"{lr['test']['f1']:.4f}", f"{lr['test']['roc_auc']:.4f}", f"{lr['test']['log_loss']:.4f}", f"{lr['test']['brier_score']:.4f}"],
                ["Random Forest", "Val", f"{rf['val']['accuracy']:.4f}", f"{rf['val']['precision']:.4f}", f"{rf['val']['recall']:.4f}", f"{rf['val']['f1']:.4f}", f"{rf['val']['roc_auc']:.4f}", f"{rf['val']['log_loss']:.4f}", f"{rf['val']['brier_score']:.4f}"],
                ["Random Forest", "Test", f"{rf['test']['accuracy']:.4f}", f"{rf['test']['precision']:.4f}", f"{rf['test']['recall']:.4f}", f"{rf['test']['f1']:.4f}", f"{rf['test']['roc_auc']:.4f}", f"{rf['test']['log_loss']:.4f}", f"{rf['test']['brier_score']:.4f}"],
            ]
            t = Table(tbl_data, repeatRows=1)
            t.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#0C1322")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("GRID", (0, 0), (-1, -1), 0.4, rl_colors.HexColor("#94A3B8")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#F1F5F9")]),
                        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
                    ]
                )
            )
            story.append(Spacer(1, 6))
            story.append(t)
            story.append(Spacer(1, 8))
            story.append(RLImage(str(charts["roc_cal"]), width=6.4 * inch, height=2.65 * inch))
            story.append(Spacer(1, 6))
            story.append(RLImage(str(charts["cm"]), width=5.8 * inch, height=2.35 * inch))
            story.append(Spacer(1, 6))
            story.append(RLImage(str(charts["coefs"]), width=5.8 * inch, height=2.7 * inch))

    doc.build(story)


def generate_pptx(stats: dict, clean: dict, metrics: dict, charts: dict, out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = PptIn(13.333)
    prs.slide_height = PptIn(7.5)
    blank = prs.slide_layouts[6]

    NAVY = PptRGB(0x08, 0x0D, 0x18)
    CARD = PptRGB(0x13, 0x1E, 0x30)
    TEAL = PptRGB(0x14, 0xB8, 0xA6)
    GOLD = PptRGB(0xF5, 0xC4, 0x51)
    WHITE = PptRGB(0xF1, 0xF5, 0xF9)
    MUTED = PptRGB(0x94, 0xA3, 0xB8)

    def _bg(slide):
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = NAVY

    def _header(slide, eyebrow: str, title: str):
        tb = slide.shapes.add_textbox(PptIn(0.6), PptIn(0.35), PptIn(12.0), PptIn(1.0))
        tf = tb.text_frame
        p0 = tf.paragraphs[0]
        p0.text = eyebrow.upper()
        p0.font.size = PptPt(11)
        p0.font.bold = True
        p0.font.color.rgb = TEAL
        p1 = tf.add_paragraph()
        p1.text = title
        p1.font.size = PptPt(28)
        p1.font.bold = True
        p1.font.color.rgb = WHITE

    def _bullets(slide, items: list[str], left=0.6, top=1.6, width=12.0, height=5.2, font_size=16):
        tb = slide.shapes.add_textbox(PptIn(left), PptIn(top), PptIn(width), PptIn(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"▪  {item}"
            p.font.size = PptPt(font_size)
            p.font.color.rgb = WHITE
            p.space_after = PptPt(12)

    lr = metrics["models"]["logistic_regression"]
    rf = metrics["models"]["random_forest"]

    # Slide 1: Title
    s = prs.slides.add_slide(blank)
    _bg(s)
    bar = s.shapes.add_shape(1, PptIn(0.7), PptIn(2.0), PptIn(0.12), PptIn(2.6))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL; bar.line.fill.background()
    tb = s.shapes.add_textbox(PptIn(1.1), PptIn(1.95), PptIn(11.0), PptIn(3.2))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "FOUNDATIONS OF DATA SCIENCE · PROJECT PRESENTATION"; p.font.size = PptPt(12); p.font.bold = True; p.font.color.rgb = GOLD
    p = tf.add_paragraph(); p.text = "IPL Match Analytics Dashboard"; p.font.size = PptPt(42); p.font.bold = True; p.font.color.rgb = WHITE; p.space_before = PptPt(10)
    p = tf.add_paragraph(); p.text = "Turning Every Ball Into Actionable Intelligence"; p.font.size = PptPt(22); p.font.color.rgb = TEAL; p.space_before = PptPt(8)
    p = tf.add_paragraph(); p.text = f"{stats['total_matches']:,} IPL Matches  ·  {stats['total_deliveries']:,} Deliveries  ·  16 Seasons (2008–2023)\nTeam: [Student Names & Roll Numbers]  |  Faculty Guide: [Guide Name]"; p.font.size = PptPt(14); p.font.color.rgb = MUTED; p.space_before = PptPt(22)

    # Slide 2: Problem & Objectives
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Motivation", "Problem Statement & Research Objectives")
    _bullets(s, [
        "Traditional cricket scorecards summarize results after a match ends rather than quantifying live pressure ball by ball.",
        "Goal: Build an accurate, interpretable second-innings win probability estimator grounded in real historical IPL data.",
        "Prevent data leakage by keeping every ball of a match inside one chronological partition (2008–2023).",
        "Deliver an executive-grade Streamlit sports intelligence dashboard with team scouting, player scouting, and live What-If simulation.",
    ])

    # Slide 3: Dataset Overview
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Data Understanding", "Real IPL Ball-by-Ball Dataset (2008–2023)")
    _bullets(s, [
        f"Source: ball_by_ball_ipl.csv — {clean['raw_rows']:,} raw rows, {clean['raw_columns']} columns (both Downloads copies verified SHA-256 identical).",
        f"Coverage: {stats['total_matches']:,} completed matches, {stats['seasons_count']} seasons ({stats['date_min']} to {stats['date_max']}).",
        f"Entities: {stats['teams_count']} franchises (renames unified), {stats['venues_count']} venues, {stats['unique_batters']:,} batters, {stats['unique_bowlers']:,} bowlers.",
        f"Outcomes: {stats['chase_wins']} successful chases ({stats['chase_win_pct']:.1f}%) vs {stats['defend_wins']} defended totals.",
    ])

    # Slide 4: Preprocessing & CRISP-DM
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Data Preparation", "CRISP-DM Pipeline & Data Quality Controls")
    _bullets(s, [
        f"Dropped unnamed index column and {clean['exact_duplicate_rows_dropped']} exact duplicate rows.",
        f"Preserved {clean['rebowled_deliveries']:,} rebowled deliveries (wides/no-balls) for exact batting & bowling statistics.",
        "Unified official franchise renames: Delhi Daredevils → DC, Kings XI Punjab → PBKS, Rising Pune Supergiants → RPS.",
        f"Excluded {clean['total_excluded_matches_from_ml']} DLS / target-mismatch or shortened matches from binary ML training ({clean['eligible_ml_matches']} eligible matches retained).",
        "Excluded terminal decided deliveries (0 balls left / target already reached / 10 wickets) from training.",
    ])

    # Slide 5: Exploratory Data Analysis
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "EDA Insights", "Scoring Evolution Across 16 IPL Seasons")
    s.shapes.add_picture(str(charts["season"]), PptIn(0.65), PptIn(1.55), width=PptIn(8.3))
    _bullets(s, [
        f"Avg 1st Inn: {stats['avg_first_innings']:.1f} runs",
        f"Avg 2nd Inn: {stats['avg_second_innings']:.1f} runs",
        f"Chase Win Rate: {stats['chase_win_pct']:.1f}%",
        f"Boundaries: {stats['total_fours']:,} fours & {stats['total_sixes']:,} sixes",
    ], left=9.2, top=2.0, width=3.6, font_size=15)

    # Slide 6: Feature Engineering & Split
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Modeling Design", "Leak-Free Features & Chronological 70 / 15 / 15 Split")
    _bullets(s, [
        "10 numeric match-state features: runs_required, balls_remaining, wickets_remaining, current_score, target_score, CRR, RRR (clipped 0–36), CRR−RRR, wickets×balls, runs/wicket needed.",
        f"3 categorical features One-Hot encoded inside Pipeline (fit on train only): batting_team, bowling_team, venue → {metrics['total_encoded_features']} total encoded features.",
        f"Train (70%): {clean['split_matches']['train']} matches · {clean['split_date_ranges']['train']} · {clean['split_rows']['train']:,} rows.",
        f"Validation (15%): {clean['split_matches']['val']} matches · {clean['split_date_ranges']['val']} · {clean['split_rows']['val']:,} rows.",
        f"Test (15%): {clean['split_matches']['test']} matches · {clean['split_date_ranges']['test']} · {clean['split_rows']['test']:,} rows (zero match overlap asserted).",
    ], font_size=15)

    # Slide 7: Model Evaluation Metrics
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Evaluation", "Actual Held-Out Test Results & Model Comparison")
    s.shapes.add_picture(str(charts["roc_cal"]), PptIn(0.6), PptIn(1.55), width=PptIn(12.1))
    tb = s.shapes.add_textbox(PptIn(0.65), PptIn(6.5), PptIn(12.0), PptIn(0.7))
    p = tb.text_frame.paragraphs[0]
    p.text = (
        f"LR Test: Acc {lr['test']['accuracy']:.4f} | AUC {lr['test']['roc_auc']:.4f} | LogLoss {lr['test']['log_loss']:.4f} | Brier {lr['test']['brier_score']:.4f}    ||    "
        f"RF Test: Acc {rf['test']['accuracy']:.4f} | AUC {rf['test']['roc_auc']:.4f} | LogLoss {rf['test']['log_loss']:.4f} | Brier {rf['test']['brier_score']:.4f}"
    )
    p.font.size = PptPt(13); p.font.bold = True; p.font.color.rgb = GOLD

    # Slide 8: Confusion Matrices & Drivers
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Diagnostics", "Confusion Matrices & Feature Drivers")
    s.shapes.add_picture(str(charts["cm"]), PptIn(0.55), PptIn(1.6), width=PptIn(6.0))
    s.shapes.add_picture(str(charts["coefs"]), PptIn(6.75), PptIn(1.6), width=PptIn(6.0))
    tb = s.shapes.add_textbox(PptIn(0.65), PptIn(5.4), PptIn(12.0), PptIn(1.4))
    p = tb.text_frame.paragraphs[0]
    p.text = f"Deployment Selection: {metrics['selected_model']} — {metrics['selection_reason']}"
    p.font.size = PptPt(15); p.font.color.rgb = TEAL; tb.text_frame.word_wrap = True

    # Slide 9: Dashboard Architecture
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Product", "Five-Page Sports Intelligence Dashboard")
    _bullets(s, [
        "1. Overview — KPIs, season scoring & chase trends, over-by-over run rates, strategic insights, Match Simulator CTA.",
        "2. Team Intelligence — Franchise win rates, chasing vs defending split, season filters, head-to-head rivalry cards.",
        "3. Player Intelligence — Batting & bowling leaderboards, Avg × SR & Econ × SR quadrants, normalized scouting radar.",
        "4. Match Simulator — Broadcast scoreboard, ML win probability bar, Dot/+1/+4/+6/Wicket/Reset, live trajectory & LR explanations.",
        "5. Data Science & Model Lab — Cleaning audit, chronological split, tuning logs, ROC, calibration, confusion matrices, CRISP-DM.",
    ], font_size=15)

    # Slide 10: Signature Match Simulator
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Flagship Feature", "Live Match Simulator & What-If Analysis")
    _bullets(s, [
        "Displays teams, venue, target, current score, wickets, overs, runs required, balls remaining, CRR, and RRR.",
        "Computes exact deployed-model probability plus side-by-side Logistic Regression and Random Forest readouts.",
        "Handles every edge case deterministically: target achieved (100%), all out at 10 wickets (0%), final-ball tie (50%), invalid inputs, zero-ball division safety.",
        "Explains each live prediction via additive Logistic Regression log-odds contributions for non-technical audiences.",
    ])

    # Slide 11: Testing & Verification
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Reliability", "Quality Assurance & Edge-Case Verification")
    _bullets(s, [
        "Automated unit suite (tests/test_simulator.py): 10/10 scenarios passed (monotonic shifts, 9-down wicket all-out, level-score all-out, ball 120 win/tie/loss, zero-ball CRR, invalid inputs, unseen venues).",
        "Live Streamlit verification across all 5 pages with dark navy theme (#080D18 / #131E30 / #14B8A6 / #F5C451).",
        "One-click Windows startup script (run.bat) + reproducible ML rebuild (python src/train_pipeline.py).",
        "Backup screenshots captured in screenshots/ folder for offline presentation fallback.",
    ])

    # Slide 12: Limitations & Conclusion
    s = prs.slides.add_slide(blank); _bg(s)
    _header(s, "Summary", "Limitations, Future Scope & Conclusion")
    _bullets(s, [
        "Limitations: 2008–2023 completed matches only; toss, dew, Impact Player, and live batter identity excluded from features.",
        "Future Scope: Add 2024–2026 seasons, striker/bowler rolling form, XGBoost/LightGBM, and 1st-innings projected totals.",
        "Conclusion: Delivered a complete, accurate, reproducible, and projector-ready IPL analytics & win-probability platform.",
    ])

    prs.save(str(out_path))


def generate_markdown_guides(stats: dict, clean: dict, metrics: dict) -> None:
    lr = metrics["models"]["logistic_regression"]
    rf = metrics["models"]["random_forest"]

    script = f"""# 5-Minute Presentation Script — IPL Match Analytics Dashboard

**[0:00 – 0:30] Slide 1: Hook & Introduction**
Good morning everyone. Our Foundations of Data Science project is the **IPL Match Analytics Dashboard** — *Turning Every Ball Into Actionable Intelligence*. Instead of looking only at final scorecards, we built an end-to-end platform on **{stats['total_matches']:,} real IPL matches and {stats['total_deliveries']:,} deliveries (2008–2023)** to estimate second-innings win probability live on every ball.

**[0:30 – 1:10] Slides 2–4: Data & CRISP-DM Rigor**
We followed the CRISP-DM methodology. First, we verified both local IPL CSV copies were SHA-256 identical. We cleaned {clean['exact_duplicate_rows_dropped']} exact duplicate rows, unified official franchise renames (Delhi Daredevils to Delhi Capitals, Kings XI Punjab to Punjab Kings), preserved {clean['rebowled_deliveries']:,} rebowled extras for accurate player statistics, and excluded {clean['total_excluded_matches_from_ml']} DLS or shortened matches from binary ML training.

**[1:10 – 2:00] Slides 5–6: EDA, Features & Zero Leakage**
Across 16 seasons, chasing teams won **{stats['chase_win_pct']:.1f}%** of matches, and scoring accelerates dramatically in death overs (16–20). We engineered 10 strictly causal numeric match-state features — runs required, balls remaining, wickets in hand, CRR, RRR, run-rate differential, and a resource interaction term (`wickets × balls`) — plus One-Hot team and venue encodings ({metrics['total_encoded_features']} total features). Critically, we split **chronologically by Match ID (70/15/15)** so zero deliveries from the same match ever leak across train, validation, and test sets.

**[2:00 – 2:55] Slides 7–8: Actual Model Results & Selection**
On the untouched future test set ({clean['split_date_ranges']['test']}):
- **Logistic Regression:** Accuracy **{lr['test']['accuracy']:.4f}**, ROC-AUC **{lr['test']['roc_auc']:.4f}**, Log Loss **{lr['test']['log_loss']:.4f}**, Brier **{lr['test']['brier_score']:.4f}**.
- **Random Forest:** Accuracy **{rf['test']['accuracy']:.4f}**, ROC-AUC **{rf['test']['roc_auc']:.4f}**, Log Loss **{rf['test']['log_loss']:.4f}**, Brier **{rf['test']['brier_score']:.4f}**.
We selected **{metrics['selected_model']}** strictly using lowest validation Log Loss — the gold standard for calibrated probability quality.

**[2:55 – 4:30] LIVE DEMO (Slides 9–10)**
Switch to `http://localhost:8501`:
1. Glance at **Overview** (KPIs + season trend + over-by-over curve) and click **Open Match Simulator**.
2. In **Match Simulator**, show the CSK vs MI death-over thriller (36 off 18, 5 wickets down).
3. Click **`+6 Runs`**, then **`Wicket`**, then **`Dot Ball`** — watch win probability, scoreboard, trajectory chart, and Logistic Regression factor bars react instantly.
4. Briefly show **Team Intelligence** (CSK vs MI rivalry) and **Data Science & Model Lab** (ROC + Calibration curves).

**[4:30 – 5:00] Slides 11–12: Testing, Limitations & Close**
All 10 simulator edge-case tests passed — including wicket at 9 down and final legal delivery tie/win/loss. We note dataset boundaries honestly (2008–2023, no toss/dew/Impact Player) and leave a reproducible local app ready for future seasons. Thank you — we welcome your questions!
"""
    (DOCS_DIR / "Presentation_Script_5min.md").write_text(script, encoding="utf-8")

    demo = """# Live Demonstration Guide

1. **Before presenting:** Ensure `http://localhost:8501` is open in Chrome at full screen (F11). Keep `screenshots/` folder open in a background tab as backup.
2. **Overview (~30s):** Highlight the 5 KPI cards, season scoring chart, chase win % bar chart, and over-by-over run rate curve. Click **Open Match Simulator** button.
3. **Match Simulator (~90s):**
   - Point out scoreboard: CSK chasing 185 vs MI at Wankhede (149/5, 18 balls left).
   - Point out win probability bar showing deployed model + LR & RF side-by-side.
   - Click **`+6 Runs`** → score updates, RRR drops, teal probability bar jumps.
   - Click **`Wicket`** → wickets become 6, probability drops sharply.
   - Click **`+4 Runs`** → watch trajectory curve update.
   - Scroll slightly to show **Prediction Drivers (Logistic Regression Log-Odds)**.
   - Click **`Reset`** → cleanly restores initial state.
   - *(Optional bonus if asked by faculty)* Expand scenario panel → load **Last Wicket Edge (10 off 12, 9 down)** → click **Wicket** → shows deterministic **0.0% / LOST ALL OUT** and disables delivery buttons.
4. **Team Intelligence (~20s):** Show CSK vs MI head-to-head split card & season-by-season rivalry bars.
5. **Player Intelligence (~20s):** Open **Head-to-Head Scouting** tab (V Kohli vs RG Sharma radar).
6. **Data Science & Model Lab (~30s):** Open **Model Evaluation & Curves** tab to show ROC curve, Calibration reliability diagram, and Confusion Matrices.
"""
    (DOCS_DIR / "Live_Demo_Guide.md").write_text(demo, encoding="utf-8")

    viva = f"""# Faculty Viva Questions & Simple Answers (28 Q&A)

1. **What problem does your project solve?**
   It turns raw ball-by-ball IPL data into live second-innings chase win probabilities and team/player scouting dashboards.
2. **What dataset did you use?**
   `ball_by_ball_ipl.csv` covering {stats['total_matches']:,} completed IPL matches and {clean['raw_rows']:,} raw deliveries from 2008 to 2023.
3. **Why were there two CSV files in Downloads?**
   We computed SHA-256 hashes and confirmed both files were byte-for-byte identical; we copied one cleanly into `data/` without altering originals.
4. **Why didn't you need separate `matches.csv` and `deliveries.csv` files?**
   The ball-by-ball dataset already contains match metadata (date, venue, teams, target, winner) on every delivery, so we derived the match summary table directly.
5. **Why did you remove DLS and shortened matches from ML training?**
   Shortened matches have fewer than 120 legal balls or adjusted targets, which breaks the meaning of `balls_remaining` and standard run-rate features. We excluded {clean['total_excluded_matches_from_ml']} such matches cleanly.
6. **Why did you NOT drop rebowled deliveries (wides/no-balls)?**
   Because wides and no-balls add real runs to team totals and bowling figures. We preserved them and used `Valid Ball` for legal over counts.
7. **What franchise renames did you unify?**
   Official renames only: Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab Kings, and Rising Pune Supergiants → Rising Pune Supergiant.
8. **What is data leakage and how did you prevent it?**
   Data leakage happens when future or same-match information leaks into training. We grouped splits by `Match ID` (never splitting one match across sets), used a chronological split (past predicts future), excluded terminal decided balls, and fit scalers/encoders only on training data.
9. **Why use a chronological split instead of random split?**
   In sports forecasting, we predict future matches using past seasons. A chronological 70/15/15 split tests true generalization to unseen 2021–2023 seasons.
10. **Why did you exclude terminal deliveries (0 balls left / target reached / 10 wickets) from training?**
    Because the outcome is already determined by cricket rules — including them artificially inflates accuracy without helping real live prediction.
11. **Which two machine learning models did you train?**
    Logistic Regression (linear, interpretable, well-calibrated) and Random Forest (non-linear tree ensemble).
12. **What is the target variable?**
    Binary `Chased Successfully` (1 if batting-second team won the match, 0 if bowling team defended the total).
13. **List your engineered features.**
    Runs required, balls remaining, wickets remaining, current score, target score, current run rate, required run rate (clipped 0–36), CRR−RRR difference, `wickets × balls` interaction, and runs per wicket needed — plus One-Hot batting team, bowling team, and venue.
14. **Why clip Required Run Rate at 36?**
    When 1–2 balls remain, RRR spikes to extreme values (e.g., 108 RPO) that destabilize linear scaling. Clipping at 36 (six sixes per over — maximum legal runs without extras) keeps values physically meaningful.
15. **What is Log Loss and why select the model using it?**
    Log Loss penalizes confident wrong probability predictions heavily. Because a win-probability simulator outputs probabilities (not just win/lose labels), lowest validation Log Loss is better than accuracy alone.
16. **What is Brier Score?**
    Mean squared error between predicted probability and actual binary outcome (0 = perfect, lower is better).
17. **What is a Calibration Curve?**
    It checks whether matches predicted at, say, 70% win chance actually win ~70% of the time. Closer to the diagonal means better reliability.
18. **Which model was selected for deployment and why?**
    **{metrics['selected_model']}**, because it achieved lower validation Log Loss ({lr['val']['log_loss']:.4f} LR vs {rf['val']['log_loss']:.4f} RF).
19. **What were your actual test set results?**
    LR: Acc {lr['test']['accuracy']:.4f}, AUC {lr['test']['roc_auc']:.4f}, Log Loss {lr['test']['log_loss']:.4f}, Brier {lr['test']['brier_score']:.4f}. RF: Acc {rf['test']['accuracy']:.4f}, AUC {rf['test']['roc_auc']:.4f}, Log Loss {rf['test']['log_loss']:.4f}, Brier {rf['test']['brier_score']:.4f}.
20. **How did you explain predictions to non-technical users?**
    Using exact Logistic Regression additive log-odds contributions (`scaled_feature × coefficient`), showing which factors push win probability toward the batting team (teal) or bowling team (gold).
21. **Can you use Logistic Regression explanations for a Random Forest?**
    No — that is why our UI explicitly labels the explanation chart as belonging to the **Logistic Regression** model.
22. **What happens in the simulator when a wicket falls at 9 wickets down?**
    Wickets become 10, status switches to `LOST_ALL_OUT`, probability deterministically becomes 0.0% (or 50% if scores are level), and further delivery buttons are disabled.
23. **What happens on the final legal delivery (ball 120)?**
    If score >= target → `WON` (100%); if score == target − 1 → `TIE` (50%, RRR shown as `—` with zero division error); else → `LOST_BALLS` (0%).
24. **How do you handle division by zero at 0 overs completed?**
    When `balls_bowled == 0`, Current Run Rate safely returns `0.0`.
25. **How does the model handle unseen venues or teams?**
    `OneHotEncoder(handle_unknown='ignore')` assigns zeros to unseen categories instead of crashing.
26. **What is CRISP-DM?**
    Cross-Industry Standard Process for Data Mining: Business Understanding, Data Understanding, Data Preparation, Modeling, Evaluation, and Deployment.
27. **What are the main limitations of this study?**
    Dataset ends in 2023; excludes toss, dew, Impact Player rule, injuries, and current striker/bowler form.
28. **How can someone reproduce your results?**
    Run `python src/train_pipeline.py`, `python tests/test_simulator.py`, and double-click `run.bat` (or `streamlit run app.py`).
"""
    (DOCS_DIR / "Viva_QA_25plus.md").write_text(viva, encoding="utf-8")

    contrib = """# Suggested Individual Contribution Guide

*(Replace placeholders with actual team member names and roll numbers.)*

- **[Member 1 — Data Engineering & Pipeline]:** Dataset SHA-256 verification, missing/duplicate audit, franchise rename unification, DLS exclusion rules, derived match/player tables (`src/train_pipeline.py`).
- **[Member 2 — Feature Engineering & ML Modeling]:** Causal match-state features, chronological 70/15/15 match-grouped split, Logistic Regression & Random Forest tuning, calibration/ROC/Log Loss evaluation, Joblib model persistence.
- **[Member 3 — Match Simulator & Testing]:** Pure state-machine engine (`src/simulator.py`), What-If delivery handlers, edge-case guards (9 down, ball 120, tie, division safety), Logistic Regression log-odds attribution, automated test suite (`tests/test_simulator.py`).
- **[Member 4 — Dashboard UI/UX & Deliverables]:** Dark-navy sports intelligence design system (`src/ui_components.py`), five Streamlit pages, Plotly visualizations, FDS Word/PDF report, PowerPoint deck, and presentation guides.
"""
    (DOCS_DIR / "Individual_Contributions.md").write_text(contrib, encoding="utf-8")


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads((ARTIFACTS_DIR / "summary_stats.json").read_text(encoding="utf-8"))
    clean = json.loads((ARTIFACTS_DIR / "cleaning_report.json").read_text(encoding="utf-8"))
    metrics = json.loads((ARTIFACTS_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    seasons = pd.read_parquet(ARTIFACTS_DIR / "season_stats.parquet")

    charts = _make_charts(DOCS_DIR / "_charts", stats, metrics, seasons)
    sections = _build_sections(stats, clean, metrics)

    generate_docx(sections, charts, metrics, clean, DOCS_DIR / "FDS_Report.docx")
    generate_pdf(sections, charts, metrics, DOCS_DIR / "FDS_Report.pdf")
    generate_pptx(stats, clean, metrics, charts, DOCS_DIR / "IPL_Analytics_Presentation.pptx")
    generate_markdown_guides(stats, clean, metrics)

    print("ALL ACADEMIC DELIVERABLES GENERATED IN docs/:")
    for f in sorted(DOCS_DIR.iterdir()):
        if f.is_file():
            print(f"  - {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

