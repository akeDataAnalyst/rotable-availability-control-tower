from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Receiving Quality & Certificates", page_icon="", layout="wide")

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

st.title("Receiving Quality, Missing Certificates & Fix Time")

_, _, rcp_df = compute_inventory_and_receiving_kpis(
    filtered["stock_snapshots"],
    filtered["demand"],
    filtered["part_master"],
    filtered["receiving_log"],
    as_of_date=str(filters["end_date"]),
)

if rcp_df.empty:
    st.info("No receiving records match the active filters.")
else:
    overall_ncr = float(
        (
            (filtered["receiving_log"]["damaged_flag"] == 1)
            | (filtered["receiving_log"]["certificate_missing_flag"] == 1)
        ).mean()
    )
    avg_fix = float(filtered["receiving_log"]["fix_hours"].mean())
    top_sup = rcp_df.sort_values("missing_cert_rate", ascending=False).iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("Overall Receiving NCR Rate", f"{overall_ncr * 100:.1f}%")
    m2.metric("Average NCR Fix Time", f"{avg_fix:.1f} hrs")
    m3.metric(
        "Highest Missing-Cert Supplier",
        str(top_sup["supplier_id"]),
        f"{float(top_sup['missing_cert_rate']) * 100:.1f}% missing cert",
    )

    fig_sup = px.bar(
        rcp_df.melt(
            id_vars=["supplier_id"],
            value_vars=["missing_cert_rate", "damaged_rate"],
            var_name="issue_type",
            value_name="rate",
        ),
        x="supplier_id",
        y="rate",
        color="issue_type",
        barmode="group",
        title="Missing-Certificate Rate vs. Damaged Rate by Supplier",
        labels={"supplier_id": "Supplier", "rate": "Rate", "issue_type": "Issue Type"},
        template="plotly_white",
        height=400,
    )
    st.plotly_chart(fig_sup, use_container_width=True)
    st.dataframe(rcp_df, use_container_width=True, hide_index=True)