# IPL Match Analytics Dashboard

**Turning Every Ball Into Actionable Intelligence**

A dark-navy Streamlit sports intelligence dashboard built on real IPL ball-by-ball data (2008–2023; 1,005 completed matches, 239,693 recorded deliveries).

## Dashboard Pages

1. **Overview** — Key IPL KPIs, season scoring & chase win-rate trends, over-by-over run rates, phase breakdown, and strategic insights.
2. **Team Intelligence** — Season-range filtering, franchise win efficiency, chasing vs defending split, and head-to-head rivalry comparison.
3. **Player Intelligence** — Career batting & bowling leaderboards, efficiency quadrants, and side-by-side scouting radar comparison.
4. **Match Simulator** — Second-innings scoreboard, deployed ML win probability (Random Forest, plus Logistic Regression readout), interactive what-if buttons (`Dot Ball | +1 Run | +4 Runs | +6 Runs | Wicket | Reset`), probability shift chart, and Logistic Regression log-odds explanations.
5. **Data Science & Model Lab** — CRISP-DM workflow, data cleaning audit, chronological 70/15/15 match-level split, tuning logs, ROC curves, calibration plots, confusion matrices, and feature drivers.

## Project Structure

```text
IPL-Match-Analytics-Dashboard/
├── .streamlit/
│   └── config.toml               # Dark navy & teal Streamlit theme
├── artifacts/                    # Precomputed Parquet & JSON summaries
├── data/
│   └── ball_by_ball_ipl.csv      # Source dataset (used only for retraining)
├── models/
│   ├── deployment_model.json     # Selected deployment model metadata
│   ├── logistic_regression.joblib
│   └── random_forest.joblib
├── src/
│   ├── __init__.py
│   ├── config.py                 # Paths, theme tokens, feature definitions
│   ├── data_loader.py            # Cached artifact and model loaders
│   ├── simulator.py              # Second-innings state machine & ML engine
│   ├── train_pipeline.py         # Preprocessing, CV split & model training
│   └── ui_components.py          # Styling system, KPI cards & Plotly theme
├── views/
│   ├── __init__.py
│   ├── overview.py
│   ├── team_intel.py
│   ├── player_intel.py
│   ├── match_simulator.py
│   └── model_lab.py
├── tests/
│   └── test_simulator.py         # Edge-case unit test suite
├── .gitignore
├── .python-version
├── app.py                        # Main Streamlit entrypoint
├── README.md
├── requirements.txt
└── run.bat                       # Windows one-click launcher
```

## Quick Start (Windows)

Double-click `run.bat`, or run:

```bash
pip install -r requirements.txt
python -m streamlit run app.py --server.port 8501
```

Open: `http://localhost:8501`

## Rebuild Models & Artifacts (Optional)

```bash
python src/train_pipeline.py
```

## Run Functional Tests

```bash
python tests/test_simulator.py
```

## Model Summary (Held-Out Test Set: 2021–2023, 146 Unseen Matches)

- **Selected Deployment Model:** Random Forest (selected by lowest validation Log Loss: `0.4232` vs `0.4359`)
- **Random Forest (Test):** Accuracy `77.26%`, ROC-AUC `0.8480`, Log Loss `0.4813`, Brier `0.1585`
- **Logistic Regression (Test):** Accuracy `75.52%`, ROC-AUC `0.8366`, Log Loss `0.5105`, Brier `0.1689`
- **Majority Baseline (Test):** Accuracy `54.59%`, Log Loss `0.6998`, Brier `0.2533`
