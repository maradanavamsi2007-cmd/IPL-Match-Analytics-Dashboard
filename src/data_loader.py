"""Cached loaders for precomputed artifacts and trained ML models."""
from __future__ import annotations

import json
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, MODELS_DIR


@st.cache_data(show_spinner=False)
def load_summary_stats() -> dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / "summary_stats.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_cleaning_report() -> dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / "cleaning_report.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_metrics() -> dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / "model_metrics.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_matches() -> pd.DataFrame:
    df = pd.read_parquet(ARTIFACTS_DIR / "match_summary.parquet")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


@st.cache_data(show_spinner=False)
def load_batting_stats() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "batting_stats.parquet")


@st.cache_data(show_spinner=False)
def load_bowling_stats() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "bowling_stats.parquet")


@st.cache_data(show_spinner=False)
def load_season_stats() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "season_stats.parquet")


@st.cache_data(show_spinner=False)
def load_over_stats() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "over_stats.parquet")


@st.cache_resource(show_spinner=False)
def load_models() -> dict[str, Any]:
    meta = json.loads((MODELS_DIR / "deployment_model.json").read_text(encoding="utf-8"))
    lr = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    rf = joblib.load(MODELS_DIR / "random_forest.joblib")
    return {
        "meta": meta,
        "logistic_regression": lr,
        "random_forest": rf,
        "deployed": lr if meta["selected_key"] == "logistic_regression" else rf,
    }

