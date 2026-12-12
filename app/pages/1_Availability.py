from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.main import load_raw_data, render_sidebar_filters
from src.kpis import _filter_datasets, compute_availability_and_pareto

raw_data = load_raw_data()
filters = render_sidebar_filters(raw_data)
filtered = _filter_datasets(
    raw_data,
    aircraft_type=str(filters["aircraft_type"]),
    criticality_tier=str(filters["criticality_tier"]),
    start_date=str(filters["start_date"]),
    end_date=str(filters["end_date"]),
)

st.title("Maintenance Task Availability & Delay-Cause Pareto")

metrics, pareto_df = compute_availability_and_pareto(
    filtered["demand"], filtered["part_master"], filtered["orders"]
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Task Fill Rate", f"{metrics['task_fill_rate'] * 100:.1f}%")
m2.metric("Tasks Supplied at Start", f"{metrics['tasks_fully_supplied']:,d} / {metrics['tasks_started']:,d}")
m3.metric("AOG Events & MTTR", f"{metrics['aog_events']:,d}", f"{metrics['aog_mttr_hours']:.1f}h avg")
m4.metric("Expedite Share", f"{metrics['expedite_share'] * 100:.1f}%", f"AED {metrics['expedite_surcharge_aed']:,.0f}")

st.subheader("80/20 Delay-Cause Pareto (Total Delay Minutes)")
if pareto_df.empty:
    st.info("No delayed material tasks in the filtered slice.")
else:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=pareto_df["delay_cause"],
            y=pareto_df["total_delay_minutes"],
            name="Total Delay Minutes",
            marker_color="#1f4e78",
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pareto_df["delay_cause"],
            y=pareto_df["cum_share_pct"],
            name="Cumulative Share (%)",
            mode="lines+markers+text",
            text=[f"{v:.1f}%" for v in pareto_df["cum_share_pct"]],
            textposition="top center",
            line=dict(color="#d95f02", width=3),
            yaxis="y2",
        )
    )
    fig.add_hline(y=80, line_dash="dash", line_color="#b2182b", yref="y2", annotation_text="80% Cutoff")
    fig.update_layout(
        xaxis_title="Delay Cause",
        yaxis=dict(title="Total Delay Minutes"),
        yaxis2=dict(title="Cumulative Share (%)", overlaying="y", side="right", range=[0, 108]),
        template="plotly_white",
        height=430,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pareto_df.reset_index(drop=True), use_container_width=True, hide_index=True)

st.subheader("Fill Rate by Check Type")
dem_sched = filtered["demand"].merge(
    filtered["maintenance_schedule"][["task_id", "check_type"]], on="task_id", how="left"
)
if not dem_sched.empty:
    t_grp = dem_sched.groupby(["check_type", "task_id"], as_index=False).agg(
        all_issued=("qty_issued", lambda s: bool((s >= dem_sched.loc[s.index, "qty_required"]).all())),
        max_delay=("delay_minutes", "max"),
    )
    t_grp["on_time"] = t_grp["all_issued"] & (t_grp["max_delay"] == 0)
    by_check = (
        t_grp.groupby("check_type", as_index=False)
        .agg(tasks_started=("task_id", "count"), on_time_tasks=("on_time", "sum"))
    )
    by_check["fill_rate_pct"] = np.round((by_check["on_time_tasks"] / by_check["tasks_started"]) * 100.0, 2)
    st.dataframe(by_check.reset_index(drop=True), use_container_width=True, hide_index=True)