from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Rotable Exchange Loop", page_icon="🔄", layout="wide")

from app.main import load_raw_data, render_sidebar_filters
from src.kpis import _filter_datasets, compute_exchange_kpis

raw_data = load_raw_data()
filters = render_sidebar_filters(raw_data)
filtered = _filter_datasets(
    raw_data,
    aircraft_type=str(filters["aircraft_type"]),
    criticality_tier=str(filters["criticality_tier"]),
    start_date=str(filters["start_date"]),
    end_date=str(filters["end_date"]),
)

st.title("Rotable Exchange & Unserviceable Return Loop")

stage_df, ageing_df = compute_exchange_kpis(
    filtered["exchange_loop"], filtered["part_master"], as_of_date=str(filters["end_date"])
)

if ageing_df.empty:
    st.info("No open rotable exchange items for the active filter slice.")
else:
    total_open = int(ageing_df["open_rotables"].sum())
    b_0_15 = int(ageing_df[ageing_df["ageing_bucket"] == "0-15d"]["open_rotables"].sum())
    b_16_30 = int(ageing_df[ageing_df["ageing_bucket"] == "16-30d"]["open_rotables"].sum())
    b_30_plus = int(ageing_df[ageing_df["ageing_bucket"] == "30+d"]["open_rotables"].sum())
    val_30_plus = float(ageing_df[ageing_df["ageing_bucket"] == "30+d"]["value_at_risk_aed"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open Rotables in Loop", f"{total_open:,d}")
    c2.metric("0–15 Days Open", f"{b_0_15:,d}")
    c3.metric("16–30 Days Open", f"{b_16_30:,d}")
    c4.metric("30+ Days Open (At Risk)", f"{b_30_plus:,d}", f"AED {val_30_plus:,.0f}")

    fig_age = px.bar(
        ageing_df,
        x="return_lane",
        y="open_rotables",
        color="ageing_bucket",
        category_orders={"ageing_bucket": ["0-15d", "16-30d", "30+d"]},
        barmode="stack",
        title="Open Rotable Return Ageing by Lane (0–15d, 16–30d, 30+d)",
        labels={"return_lane": "Return Lane", "open_rotables": "Open Rotables", "ageing_bucket": "Ageing Bucket"},
        template="plotly_white",
        height=400,
    )
    st.plotly_chart(fig_age, use_container_width=True)

st.subheader("Stage Cycle Times & Return Lane Performance")
if not stage_df.empty:
    st.dataframe(stage_df.sort_values(["return_lane", "current_stage"]), use_container_width=True, hide_index=True)