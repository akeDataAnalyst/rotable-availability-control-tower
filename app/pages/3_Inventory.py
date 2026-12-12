from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Store Inventory & Stock Accuracy", page_icon="", layout="wide")

from app.main import load_raw_data, render_sidebar_filters
from src.kpis import _filter_datasets, compute_inventory_and_receiving_kpis

raw_data = load_raw_data()
filters = render_sidebar_filters(raw_data)
filtered = _filter_datasets(
    raw_data,
    aircraft_type=str(filters["aircraft_type"]),
    criticality_tier=str(filters["criticality_tier"]),
    start_date=str(filters["start_date"]),
    end_date=str(filters["end_date"]),
)

st.title("Store Inventory Accuracy, Min/Max & Capital Efficiency")

inv_metrics, inv_audit_df, _ = compute_inventory_and_receiving_kpis(
    filtered["stock_snapshots"],
    filtered["demand"],
    filtered["part_master"],
    filtered["receiving_log"],
    as_of_date=str(filters["end_date"]),
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Inventory Accuracy", f"{inv_metrics['inventory_accuracy'] * 100:.1f}%")
m2.metric("Stock Mismatch Rate", f"{inv_metrics['stock_mismatch_rate'] * 100:.1f}%")
m3.metric("Min/Max Compliance", f"{inv_metrics['min_max_compliance'] * 100:.1f}%")
m4.metric("Inventory Turns", f"{inv_metrics['inventory_turns']:.2f}x", f"Dead stock: AED {inv_metrics['dead_stock_value_aed']:,.0f}")

if inv_audit_df.empty:
    st.info("No stock snapshot records match the selected filters.")
else:
    mismatches = inv_audit_df[inv_audit_df["system_qty"] != inv_audit_df["physical_qty"]].copy()
    dead_items = inv_audit_df[inv_audit_df["is_dead_stock"]].copy()

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader(f"System vs. Physical Discrepancies ({len(mismatches):,d} lines)")
        st.dataframe(
            mismatches[
                ["part_id", "part_family", "store_location", "system_qty", "physical_qty", "discrepancy_value_aed"]
            ].head(25),
            use_container_width=True,
            hide_index=True,
        )

    with col_right:
        st.subheader(f"Dead-Stock Items — 180d Zero Issue ({len(dead_items):,d} lines)")
        st.dataframe(
            dead_items[["part_id", "part_family", "criticality_tier", "physical_qty", "stock_value_aed"]]
            .sort_values("stock_value_aed", ascending=False)
            .head(25),
            use_container_width=True,
            hide_index=True,
        )

    fig_val = px.bar(
        inv_audit_df.groupby("part_family", as_index=False)["stock_value_aed"].sum().sort_values("stock_value_aed", ascending=False).head(15),
        x="part_family",
        y="stock_value_aed",
        title="Top 15 Part Families by Current Stock Value (AED)",
        labels={"part_family": "Part Family", "stock_value_aed": "Stock Value (AED)"},
        template="plotly_white",
        height=380,
    )
    st.plotly_chart(fig_val, use_container_width=True)