from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import AS_OF_DATE, DATA_PROCESSED_DIR, DEAD_STOCK_DAYS


def _filter_datasets(
    datasets: dict[str, pd.DataFrame],
    aircraft_type: Optional[str] = None,
    criticality_tier: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> dict[str, pd.DataFrame]:
    fleet_df = datasets["fleet"].copy()
    sched_df = datasets["maintenance_schedule"].copy()
    parts_df = datasets["part_master"].copy()
    demand_df = datasets["demand"].copy()
    exch_df = datasets["exchange_loop"].copy()
    stock_df = datasets["stock_snapshots"].copy()
    rcp_df = datasets["receiving_log"].copy()
    ord_df = datasets["orders"].copy()

    if aircraft_type and aircraft_type != "ALL":
        fleet_df = fleet_df[fleet_df["aircraft_type"] == aircraft_type]
        valid_tails = set(fleet_df["tail_id"])
        sched_df = sched_df[sched_df["tail_id"].isin(valid_tails)]
        demand_df = demand_df[demand_df["tail_id"].isin(valid_tails)]
        exch_df = exch_df[exch_df["tail_id"].isin(valid_tails)]

    if criticality_tier and criticality_tier != "ALL":
        parts_df = parts_df[parts_df["criticality_tier"] == criticality_tier]
        valid_parts = set(parts_df["part_id"])
        demand_df = demand_df[demand_df["part_id"].isin(valid_parts)]
        exch_df = exch_df[exch_df["part_id"].isin(valid_parts)]
        stock_df = stock_df[stock_df["part_id"].isin(valid_parts)]
        rcp_df = rcp_df[rcp_df["part_id"].isin(valid_parts)]
        ord_df = ord_df[ord_df["part_id"].isin(valid_parts)]

    if start_date:
        s_ts = pd.Timestamp(start_date)
        sched_df = sched_df[pd.to_datetime(sched_df["planned_start_dt"]) >= s_ts]
        demand_df = demand_df[pd.to_datetime(demand_df["required_dt"]) >= s_ts]
        exch_df = exch_df[pd.to_datetime(exch_df["removal_dt"]) >= s_ts]
        stock_df = stock_df[pd.to_datetime(stock_df["snapshot_dt"]) >= s_ts]
        rcp_df = rcp_df[pd.to_datetime(rcp_df["received_dt"]) >= s_ts]
        ord_df = ord_df[pd.to_datetime(ord_df["order_dt"]) >= s_ts]

    if end_date:
        e_ts = pd.Timestamp(end_date)
        sched_df = sched_df[pd.to_datetime(sched_df["planned_start_dt"]) <= e_ts]
        demand_df = demand_df[pd.to_datetime(demand_df["required_dt"]) <= e_ts]
        exch_df = exch_df[pd.to_datetime(exch_df["removal_dt"]) <= e_ts]
        stock_df = stock_df[pd.to_datetime(stock_df["snapshot_dt"]) <= e_ts]
        rcp_df = rcp_df[pd.to_datetime(rcp_df["received_dt"]) <= e_ts]
        ord_df = ord_df[pd.to_datetime(ord_df["order_dt"]) <= e_ts]

    return {
        "fleet": fleet_df,
        "maintenance_schedule": sched_df,
        "part_master": parts_df,
        "demand": demand_df,
        "exchange_loop": exch_df,
        "stock_snapshots": stock_df,
        "receiving_log": rcp_df,
        "orders": ord_df,
    }


def compute_availability_and_pareto(
    demand_df: pd.DataFrame,
    parts_df: pd.DataFrame,
    orders_df: pd.DataFrame,
) -> tuple[dict[str, float], pd.DataFrame]:
    if demand_df.empty:
        metrics = {
            "task_fill_rate": 0.0,
            "tasks_started": 0,
            "tasks_fully_supplied": 0,
            "aog_events": 0,
            "aog_mttr_hours": 0.0,
            "expedite_share": 0.0,
            "expedite_surcharge_aed": 0.0,
        }
        pareto_df = pd.DataFrame(
            columns=["delay_cause", "delay_count", "total_delay_minutes", "share_pct", "cum_share_pct"]
        )
        return metrics, pareto_df

    # Task-level fill rate: task is supplied at start if all its demand lines are fulfilled without delay
    task_grp = demand_df.groupby("task_id", as_index=False).agg(
        all_issued=("qty_issued", lambda s: bool((s >= demand_df.loc[s.index, "qty_required"]).all())),
        max_delay_mins=("delay_minutes", "max"),
    )
    tasks_started = int(len(task_grp))
    tasks_supplied = int((task_grp["all_issued"] & (task_grp["max_delay_mins"] == 0)).sum())
    fill_rate = float(tasks_supplied / tasks_started) if tasks_started > 0 else 0.0

    # AOG events & MTTR (in hours)
    aog_df = demand_df[demand_df["demand_type"] == "AOG_DEFECT"]
    aog_events = int(len(aog_df))
    aog_mttr_hours = float(aog_df["delay_minutes"].mean() / 60.0) if aog_events > 0 else 0.0

    # Expedite share & cost
    total_orders = int(len(orders_df))
    expedite_orders = int(orders_df["expedite_flag"].sum()) if total_orders > 0 else 0
    expedite_share = float(expedite_orders / total_orders) if total_orders > 0 else 0.0
    expedite_surcharge_aed = (
        float(orders_df.loc[orders_df["expedite_flag"] == 1, "expedite_surcharge_aed"].sum())
        if total_orders > 0
        else 0.0
    )

    metrics = {
        "task_fill_rate": round(fill_rate, 4),
        "tasks_started": tasks_started,
        "tasks_fully_supplied": tasks_supplied,
        "aog_events": aog_events,
        "aog_mttr_hours": round(aog_mttr_hours, 2),
        "expedite_share": round(expedite_share, 4),
        "expedite_surcharge_aed": round(expedite_surcharge_aed, 2),
    }

    # Delay-cause Pareto (80/20 on total delay minutes)
    delayed = demand_df[demand_df["delay_minutes"] > 0]
    if delayed.empty:
        pareto_df = pd.DataFrame(
            columns=["delay_cause", "delay_count", "total_delay_minutes", "share_pct", "cum_share_pct"]
        )
    else:
        pareto_df = (
            delayed.groupby("delay_cause", as_index=False)
            .agg(
                delay_count=("demand_id", "count"),
                total_delay_minutes=("delay_minutes", "sum"),
            )
            .sort_values("total_delay_minutes", ascending=False)
            .reset_index(drop=True)
        )
        total_mins = float(pareto_df["total_delay_minutes"].sum())
        pareto_df["share_pct"] = np.round((pareto_df["total_delay_minutes"] / total_mins) * 100.0, 2)
        pareto_df["cum_share_pct"] = np.round(pareto_df["share_pct"].cumsum(), 2)

    return metrics, pareto_df


def compute_exchange_kpis(
    exchange_df: pd.DataFrame,
    parts_df: pd.DataFrame,
    as_of_date: str = AS_OF_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if exchange_df.empty:
        stage_df = pd.DataFrame(
            columns=["return_lane", "current_stage", "records", "avg_ship_lag_days", "avg_total_tat_days"]
        )
        ageing_df = pd.DataFrame(
            columns=["return_lane", "ageing_bucket", "open_rotables", "value_at_risk_aed"]
        )
        return stage_df, ageing_df

    as_of_ts = pd.Timestamp(as_of_date)
    merged = exchange_df.merge(
        parts_df[["part_id", "part_family", "criticality_tier", "unit_cost_aed", "problem_family_flag"]],
        on="part_id",
        how="left",
    )

    rem_dt = pd.to_datetime(merged["removal_dt"], errors="coerce")
    ship_dt = pd.to_datetime(merged["return_ship_dt"], errors="coerce")
    recv_dt = pd.to_datetime(merged["repair_received_dt"], errors="coerce")
    serv_dt = pd.to_datetime(merged["serviceable_dt"], errors="coerce")

    merged["ship_lag_days"] = (ship_dt - rem_dt).dt.days
    merged["total_tat_days"] = (serv_dt - rem_dt).dt.days
    merged["open_age_days"] = np.where(
        merged["is_open"],
        (as_of_ts - rem_dt).dt.days,
        np.nan,
    )

    stage_df = (
        merged.groupby(["return_lane", "current_stage"], as_index=False)
        .agg(
            records=("exchange_id", "count"),
            avg_ship_lag_days=("ship_lag_days", "mean"),
            avg_total_tat_days=("total_tat_days", "mean"),
        )
        .round({"avg_ship_lag_days": 1, "avg_total_tat_days": 1})
    )

    open_df = merged[merged["is_open"]].copy()
    if open_df.empty:
        ageing_df = pd.DataFrame(
            columns=["return_lane", "ageing_bucket", "open_rotables", "value_at_risk_aed"]
        )
    else:
        conditions = [
            open_df["open_age_days"] <= 15,
            (open_df["open_age_days"] >= 16) & (open_df["open_age_days"] <= 30),
            open_df["open_age_days"] > 30,
        ]
        choices = ["0-15d", "16-30d", "30+d"]
        open_df["ageing_bucket"] = np.select(conditions, choices, default="0-15d")

        ageing_df = (
            open_df.groupby(["return_lane", "ageing_bucket"], as_index=False)
            .agg(
                open_rotables=("exchange_id", "count"),
                value_at_risk_aed=("unit_cost_aed", "sum"),
            )
            .round({"value_at_risk_aed": 2})
        )

    return stage_df, ageing_df


def compute_inventory_and_receiving_kpis(
    stock_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    parts_df: pd.DataFrame,
    receipts_df: pd.DataFrame,
    as_of_date: str = AS_OF_DATE,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    as_of_ts = pd.Timestamp(as_of_date)

    # 1. Inventory accuracy & min/max compliance
    if stock_df.empty:
        inv_metrics = {
            "inventory_accuracy": 0.0,
            "stock_mismatch_rate": 0.0,
            "min_max_compliance": 0.0,
            "inventory_turns": 0.0,
            "dead_stock_share_aed": 0.0,
            "dead_stock_value_aed": 0.0,
        }
        inv_audit_df = pd.DataFrame()
    else:
        s_calc = stock_df.copy()
        s_calc["exact_match"] = s_calc["system_qty"] == s_calc["physical_qty"]
        s_calc["within_minmax"] = (s_calc["physical_qty"] >= s_calc["contract_min_qty"]) & (
            s_calc["physical_qty"] <= s_calc["contract_max_qty"]
        )

        inv_accuracy = float(s_calc["exact_match"].mean())
        mismatch_rate = float((~s_calc["exact_match"]).mean())
        minmax_compliance = float(s_calc["within_minmax"].mean())

        # Latest snapshot per part/store for valuation, turns, and dead stock
        latest_snap = (
            s_calc.sort_values("snapshot_dt")
            .groupby(["part_id", "store_location"], as_index=False)
            .last()
            .merge(
                parts_df[["part_id", "part_family", "criticality_tier", "unit_cost_aed", "problem_family_flag"]],
                on="part_id",
                how="inner",
            )
        )
        latest_snap["stock_value_aed"] = np.round(latest_snap["physical_qty"] * latest_snap["unit_cost_aed"], 2)
        latest_snap["abs_discrepancy_qty"] = (latest_snap["system_qty"] - latest_snap["physical_qty"]).abs()
        latest_snap["discrepancy_value_aed"] = np.round(
            latest_snap["abs_discrepancy_qty"] * latest_snap["unit_cost_aed"], 2
        )

        # Issued demand cost & 180-day dead-stock check
        issued_dem = demand_df[demand_df["qty_issued"] > 0].merge(
            parts_df[["part_id", "unit_cost_aed"]], on="part_id", how="left"
        )
        total_issued_cost = (
            float((issued_dem["qty_issued"] * issued_dem["unit_cost_aed"]).sum()) if not issued_dem.empty else 0.0
        )
        annualized_cogs = total_issued_cost * (365.0 / 548.0)
        avg_inv_val = float(latest_snap["stock_value_aed"].sum())
        turns = float(annualized_cogs / avg_inv_val) if avg_inv_val > 0 else 0.0

        cutoff_dead = as_of_ts - pd.Timedelta(days=DEAD_STOCK_DAYS)
        recent_parts = set(
            demand_df.loc[
                (demand_df["qty_issued"] > 0) & (pd.to_datetime(demand_df["required_dt"]) >= cutoff_dead),
                "part_id",
            ]
        )
        latest_snap["is_dead_stock"] = ~latest_snap["part_id"].isin(recent_parts)
        dead_val = float(latest_snap.loc[latest_snap["is_dead_stock"], "stock_value_aed"].sum())
        dead_share = float(dead_val / avg_inv_val) if avg_inv_val > 0 else 0.0

        inv_metrics = {
            "inventory_accuracy": round(inv_accuracy, 4),
            "stock_mismatch_rate": round(mismatch_rate, 4),
            "min_max_compliance": round(minmax_compliance, 4),
            "inventory_turns": round(turns, 2),
            "dead_stock_share_aed": round(dead_share, 4),
            "dead_stock_value_aed": round(dead_val, 2),
        }
        inv_audit_df = latest_snap.sort_values("discrepancy_value_aed", ascending=False).reset_index(drop=True)

    # 2. Receiving non-conformance rate & fix time
    if receipts_df.empty:
        rcp_summary = pd.DataFrame(
            columns=[
                "supplier_id",
                "receipts_count",
                "ncr_count",
                "ncr_rate",
                "missing_cert_rate",
                "damaged_rate",
                "avg_fix_hours",
            ]
        )
    else:
        r_calc = receipts_df.copy()
        r_calc["is_ncr"] = (r_calc["damaged_flag"] == 1) | (r_calc["certificate_missing_flag"] == 1)
        rcp_summary = (
            r_calc.groupby("supplier_id", as_index=False)
            .agg(
                receipts_count=("receipt_id", "count"),
                ncr_count=("is_ncr", "sum"),
                ncr_rate=("is_ncr", "mean"),
                missing_cert_rate=("certificate_missing_flag", "mean"),
                damaged_rate=("damaged_flag", "mean"),
                avg_fix_hours=("fix_hours", "mean"),
            )
            .sort_values("ncr_rate", ascending=False)
            .reset_index(drop=True)
            .round(
                {
                    "ncr_rate": 4,
                    "missing_cert_rate": 4,
                    "damaged_rate": 4,
                    "avg_fix_hours": 1,
                }
            )
        )

    return inv_metrics, inv_audit_df, rcp_summary


def build_and_save_kpi_outputs(
    datasets: dict[str, pd.DataFrame],
    output_dir: Path = DATA_PROCESSED_DIR,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    avail_metrics, pareto_df = compute_availability_and_pareto(
        datasets["demand"], datasets["part_master"], datasets["orders"]
    )
    stage_df, ageing_df = compute_exchange_kpis(datasets["exchange_loop"], datasets["part_master"])
    inv_metrics, inv_audit_df, rcp_df = compute_inventory_and_receiving_kpis(
        datasets["stock_snapshots"],
        datasets["demand"],
        datasets["part_master"],
        datasets["receiving_log"],
    )

    overall_ncr = (
        float(
            (
                (datasets["receiving_log"]["damaged_flag"] == 1)
                | (datasets["receiving_log"]["certificate_missing_flag"] == 1)
            ).mean()
        )
        if not datasets["receiving_log"].empty
        else 0.0
    )
    overall_fix_hrs = (
        float(datasets["receiving_log"]["fix_hours"].mean()) if not datasets["receiving_log"].empty else 0.0
    )

    combined_kpi = {
        **avail_metrics,
        **inv_metrics,
        "receiving_ncr_rate": round(overall_ncr, 4),
        "receiving_avg_fix_hours": round(overall_fix_hrs, 1),
    }
    kpi_df = pd.DataFrame([{"metric": k, "value": v} for k, v in combined_kpi.items()])

    kpi_df.to_csv(output_dir / "kpi_metrics.csv", index=False)
    pareto_df.to_csv(output_dir / "delay_pareto.csv", index=False)
    ageing_df.to_csv(output_dir / "exchange_ageing.csv", index=False)
    inv_audit_df.to_csv(output_dir / "inventory_audit.csv", index=False)
    rcp_df.to_csv(output_dir / "receiving_quality.csv", index=False)

    return {
        "kpi_metrics": kpi_df,
        "delay_pareto": pareto_df,
        "exchange_stage": stage_df,
        "exchange_ageing": ageing_df,
        "inventory_audit": inv_audit_df,
        "receiving_quality": rcp_df,
    }