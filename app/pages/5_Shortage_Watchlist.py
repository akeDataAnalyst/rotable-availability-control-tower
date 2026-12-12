from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

st.set_page_config(page_title="4–8 Week Shortage Watchlist", page_icon="", layout="wide")

from app.main import load_raw_data, render_sidebar_filters
from config.settings import FORECAST_HORIZONS_DAYS
from src.kpis import _filter_datasets
from src.recommendations import generate_action_recommendations
from src.risk_model import forecast_shortage_risk

raw_data = load_raw_data()
filters = render_sidebar_filters(raw_data)
filtered = _filter_datasets(
    raw_data,
    aircraft_type=str(filters["aircraft_type"]),
    criticality_tier=str(filters["criticality_tier"]),
    start_date=str(filters["start_date"]),
    end_date=str(filters["end_date"]),
)

st.title("4–8 Week Shortage Watchlist & Onsite Action Plan")

watchlist_df = forecast_shortage_risk(filtered, as_of_date=str(filters["end_date"]))
recs_df = generate_action_recommendations(filtered, watchlist_df, as_of_date=str(filters["end_date"]))

horizon_choice = st.selectbox(
    "Lookahead Horizon",
    options=FORECAST_HORIZONS_DAYS,
    format_func=lambda d: f"{int(round(d / 7))} Weeks ({d} days)",
    index=0,
)
tier_filter = st.multiselect(
    "Risk Tier Filter",
    options=["HIGH_RISK", "MEDIUM_RISK", "LOW_RISK"],
    default=["HIGH_RISK", "MEDIUM_RISK"],
)

view_df = watchlist_df[
    (watchlist_df["horizon_days"] == horizon_choice) & (watchlist_df["risk_tier"].isin(tier_filter))
].copy()

w1, w2, w3 = st.columns(3)
w1.metric("Watchlist Parts", f"{len(view_df):,d}")
w2.metric(
    "Avg Shortage Probability",
    f"{view_df['shortage_probability'].mean() * 100:.1f}%" if not view_df.empty else "0.0%",
)
w3.metric(
    "Total Expected Exposure",
    f"AED {view_df['expected_exposure_aed'].sum():,.0f}" if not view_df.empty else "AED 0",
)

cols = [
    "part_id",
    "part_family",
    "criticality_tier",
    "problem_family_flag",
    "risk_tier",
    "serviceable_stock_qty",
    "inbound_supply_qty",
    "planned_check_demand",
    "expected_defect_demand",
    "net_buffer_after_demand",
    "shortage_probability",
    "expected_exposure_aed",
]
st.dataframe(view_df[cols] if not view_df.empty else view_df, use_container_width=True, hide_index=True)

st.subheader("Quantified Action Plan (Action, Where, Owner, Impact)")
if not recs_df.empty:
    st.dataframe(recs_df, use_container_width=True, hide_index=True)