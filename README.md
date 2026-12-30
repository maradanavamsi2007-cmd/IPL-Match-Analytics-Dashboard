# IPL Match Analytics Dashboard

**Turning Every Ball Into Actionable Intelligence**

A dark-navy, enterprise-grade Streamlit sports intelligence dashboard built on real IPL ball-by-ball data (2008–2023; 1,005 matches, 239,693 raw deliveries).

## Features

1. **Overview** — Real IPL KPIs, season scoring & chase win-rate trends, over-by-over run rates, phase breakdown, strategic insights, and direct Match Simulator CTA.
2. **Team Intelligence** — Franchise win rates, chasing vs defending split, season-range filtering, and head-to-head rivalry analytics with team accent colors.
3. **Player Intelligence** — Career batting & bowling leaderboards, Average × Strike Rate & Economy × Strike Rate quadrants, and side-by-side scouting radar comparison.
4. **Match Simulator** — Broadcast-style scoreboard, real ML win probability bar (deployed model + LR/RF comparison), interactive What-If buttons (`Dot Ball | +1 Run | +4 Runs | +6 Runs | Wicket | Reset`), live probability trajectory, and exact Logistic Regression log-odds explanations.
5. **Data Science & Model Lab** — CRISP-DM lifecycle, data cleaning audit, chronological 70/15/15 match-grouped split, hyperparameter tuning logs, ROC curves, calibration curves, confusion matrices, and feature importances.

## Quick Start (Windows)

Double-click `run.bat`, or run in terminal from the project folder:

```bash
python -m streamlit run app.py --server.port 8501
```

Open: `http://localhost:8501`

## Rebuild ML Pipeline & Artifacts

```bash
python src/train_pipeline.py
```

## Run Simulator Tests

```bash
python tests/test_simulator.py
```

## Project Structure

- `data/ball_by_ball_ipl.csv` — Copied source dataset (untouched original)
- `src/` — Config, ML pipeline, simulator engine, UI design system, 5 dashboard pages, deliverable generator
- `models/` — Trained Logistic Regression & Random Forest `.joblib` pipelines + `deployment_model.json`
- `artifacts/` — Precomputed parquet summaries, cleaning audit, and full evaluation metrics JSON
- `docs/` — FDS Report (Word & PDF), PowerPoint deck, 5-minute script, live demo guide, 25+ viva Q&A, contribution guide
- `screenshots/` — Backup screenshots captured from the live running app
- `tests/` — Edge-case unit test suite for Match Simulator

