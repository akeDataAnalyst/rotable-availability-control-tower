from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from config.settings import AS_OF_DATE, DATA_RAW_DIR, START_DATE
from src.kpis import (
    _filter_datasets,
    compute_availability_and_pareto,
    compute_exchange_kpis,
    compute_inventory_and_receiving_kpis,
)
from src.recommendations import generate_action_recommendations
from src.risk_model import forecast_shortage_risk


@st.cache_data(show_spinner="Loading operational datasets...")
def load_raw_data() -> dict[str, pd.DataFrame]:
    names = [
        "fleet",
        "maintenance_schedule",
        "part_master",
        "demand",
        "exchange_loop",
        "stock_snapshots",
        "receiving_log",
        "orders",
    ]
    missing = [n for n in names if not (DATA_RAW_DIR / f"{n}.csv").exists()]
    if missing:
        st.error(
            f"Missing raw CSVs in `{DATA_RAW_DIR}`: {missing}. "
            "Run `notebooks/01_data_generation_and_qa.ipynb` or `python -m src.generator` first."
        )
        st.stop()
    return {n: pd.read_csv(DATA_RAW_DIR / f"{n}.csv") for n in names}


def render_sidebar_filters(raw_data: dict[str, pd.DataFrame]) -> dict[str, object]:
    st.sidebar.title("Control Tower Filters")
    st.sidebar.caption("Boeing Onsite MRO Supply Chain — Abu Dhabi")

    fleet_options = ["ALL"] + sorted(raw_data["fleet"]["aircraft_type"].dropna().unique().tolist())
    crit_options = ["ALL"] + sorted(raw_data["part_master"]["criticality_tier"].dropna().unique().tolist())

    default_start = pd.Timestamp(START_DATE).date()
    default_end = pd.Timestamp(AS_OF_DATE).date()

    selected_fleet = st.sidebar.selectbox(
        "Fleet (Aircraft Type)",
        options=fleet_options,
        index=fleet_options.index(st.session_state.get("filter_fleet", "ALL"))
        if st.session_state.get("filter_fleet", "ALL") in fleet_options
        else 0,
        key="sb_fleet",
    )
    selected_crit = st.sidebar.selectbox(
        "Criticality Tier",
        options=crit_options,
        index=crit_options.index(st.session_state.get("filter_crit", "ALL"))
        if st.session_state.get("filter_crit", "ALL") in crit_options
        else 0,
        key="sb_crit",
    )
    selected_range = st.sidebar.date_input(
        "Date Window",
        value=(
            st.session_state.get("filter_start", default_start),
            st.session_state.get("filter_end", default_end),
        ),
        min_value=default_start,
        max_value=default_end,
        key="sb_dates",
    )

    if isinstance(selected_range, tuple) and len(selected_range) == 2:
        s_date, e_date = selected_range
    else:
        s_date, e_date = default_start, default_end

    st.session_state["filter_fleet"] = selected_fleet
    st.session_state["filter_crit"] = selected_crit
    st.session_state["filter_start"] = s_date
    st.session_state["filter_end"] = e_date

    return {
        "aircraft_type": selected_fleet,
        "criticality_tier": selected_crit,
        "start_date": str(s_date),
        "end_date": str(e_date),
    }


def main() -> None:
    st.set_page_config(
        page_title="Rotable Availability Control Tower",
        page_icon="✈️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    raw_data = load_raw_data()
    filters = render_sidebar_filters(raw_data)
    filtered = _filter_datasets(
        raw_data,
        aircraft_type=str(filters["aircraft_type"]),
        criticality_tier=str(filters["criticality_tier"]),
        start_date=str(filters["start_date"]),
        end_date=str(filters["end_date"]),
    )

    st.title("Rotable Availability Control Tower")
    st.markdown(
        "Onsite airline maintenance material readiness, rotable exchange & return ageing, "
        "store inventory accuracy, receiving certificate quality, and 4–8 week shortage risk."
    )

    avail_metrics, _ = compute_availability_and_pareto(
        filtered["demand"], filtered["part_master"], filtered["orders"]
    )
    _, ageing_df = compute_exchange_kpis(
        filtered["exchange_loop"], filtered["part_master"], as_of_date=str(filters["end_date"])
    )
    inv_metrics, _, _ = compute_inventory_and_receiving_kpis(
        filtered["stock_snapshots"],
        filtered["demand"],
        filtered["part_master"],
        filtered["receiving_log"],
        as_of_date=str(filters["end_date"]),
    )
    watchlist_df = forecast_shortage_risk(filtered, as_of_date=str(filters["end_date"]))
    recs_df = generate_action_recommendations(filtered, watchlist_df, as_of_date=str(filters["end_date"]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Task Fill Rate", f"{avail_metrics['task_fill_rate'] * 100:.1f}%")
    c2.metric("AOG Events (MTTR)", f"{avail_metrics['aog_events']:,d}", f"{avail_metrics['aog_mttr_hours']:.1f}h MTTR")
    c3.metric("Expedite Share", f"{avail_metrics['expedite_share'] * 100:.1f}%")
    c4.metric("Inventory Accuracy", f"{inv_metrics['inventory_accuracy'] * 100:.1f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Min/Max Compliance", f"{inv_metrics['min_max_compliance'] * 100:.1f}%")
    c6.metric("Inventory Turns", f"{inv_metrics['inventory_turns']:.2f}x")
    c7.metric("Dead-Stock Share", f"{inv_metrics['dead_stock_share_aed'] * 100:.1f}%")
    open_30_plus = (
        int(ageing_df[ageing_df["ageing_bucket"] == "30+d"]["open_rotables"].sum()) if not ageing_df.empty else 0
    )
    c8.metric("Open Returns 30+d", f"{open_30_plus:,d}")

    st.divider()
    st.subheader("Top Operational Actions Required")
    if not recs_df.empty:
        st.dataframe(recs_df, use_container_width=True, hide_index=True)
    else:
        st.info("No recommendations available for the current filter selection.")

    st.caption("Developed by Aklilu Abera | Supply Chain Data Analyst")


if __name__ == "__main__":
    main()