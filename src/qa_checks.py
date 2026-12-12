from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from config.settings import (
    CHECK_PEAK_MONTHS,
    NUM_AIRCRAFT,
    NUM_PARTS,
    NUM_PROBLEM_FAMILIES,
    PROBLEM_CERT_SUPPLIER,
    SLOW_RETURN_LANE_ROUTES,
    STOCK_MISMATCH_RATE,
)


@dataclass
class QACheckResult:
    check_name: str
    passed: bool
    metric_value: Any
    details: str


def _check_referential_integrity(datasets: dict[str, pd.DataFrame]) -> list[QACheckResult]:
    results: list[QACheckResult] = []

    fleet_tails = set(datasets["fleet"]["tail_id"])
    part_ids = set(datasets["part_master"]["part_id"])
    sched_tasks = set(datasets["maintenance_schedule"]["task_id"])
    order_ids = set(datasets["orders"]["order_id"])

    # 1. maintenance_schedule -> fleet
    orphan_sched_tails = int((~datasets["maintenance_schedule"]["tail_id"].isin(fleet_tails)).sum())
    results.append(
        QACheckResult(
            check_name="fk_maintenance_schedule_fleet",
            passed=orphan_sched_tails == 0,
            metric_value=orphan_sched_tails,
            details="maintenance_schedule.tail_id must exist in fleet.tail_id",
        )
    )

    # 2. demand -> part_master & maintenance_schedule
    demand_df = datasets["demand"]
    orphan_dem_parts = int((~demand_df["part_id"].isin(part_ids)).sum())
    orphan_dem_tasks = int((~demand_df["task_id"].isin(sched_tasks)).sum())
    results.append(
        QACheckResult(
            check_name="fk_demand_part_and_task",
            passed=(orphan_dem_parts == 0) and (orphan_dem_tasks == 0),
            metric_value={"orphan_parts": orphan_dem_parts, "orphan_tasks": orphan_dem_tasks},
            details="demand.part_id and demand.task_id must map to valid master/schedule keys",
        )
    )

    # 3. exchange_loop -> part_master & fleet
    exch_df = datasets["exchange_loop"]
    orphan_exch_parts = int((~exch_df["part_id"].isin(part_ids)).sum())
    orphan_exch_tails = int((~exch_df["tail_id"].isin(fleet_tails)).sum())
    results.append(
        QACheckResult(
            check_name="fk_exchange_loop_part_and_fleet",
            passed=(orphan_exch_parts == 0) and (orphan_exch_tails == 0),
            metric_value={"orphan_parts": orphan_exch_parts, "orphan_tails": orphan_exch_tails},
            details="exchange_loop.part_id and tail_id must exist in part_master and fleet",
        )
    )

    # 4. stock_snapshots -> part_master
    orphan_stock_parts = int((~datasets["stock_snapshots"]["part_id"].isin(part_ids)).sum())
    results.append(
        QACheckResult(
            check_name="fk_stock_snapshots_part",
            passed=orphan_stock_parts == 0,
            metric_value=orphan_stock_parts,
            details="stock_snapshots.part_id must exist in part_master.part_id",
        )
    )

    # 5. receiving_log -> part_master & orders
    rcp_df = datasets["receiving_log"]
    orphan_rcp_parts = int((~rcp_df["part_id"].isin(part_ids)).sum())
    orphan_rcp_orders = int((~rcp_df["order_id"].isin(order_ids)).sum())
    results.append(
        QACheckResult(
            check_name="fk_receiving_log_part_and_order",
            passed=(orphan_rcp_parts == 0) and (orphan_rcp_orders == 0),
            metric_value={"orphan_parts": orphan_rcp_parts, "orphan_orders": orphan_rcp_orders},
            details="receiving_log.part_id and order_id must exist in part_master and orders",
        )
    )

    # 6. orders -> part_master
    orphan_ord_parts = int((~datasets["orders"]["part_id"].isin(part_ids)).sum())
    results.append(
        QACheckResult(
            check_name="fk_orders_part",
            passed=orphan_ord_parts == 0,
            metric_value=orphan_ord_parts,
            details="orders.part_id must exist in part_master.part_id",
        )
    )

    return results


def _check_date_ordering(datasets: dict[str, pd.DataFrame]) -> list[QACheckResult]:
    results: list[QACheckResult] = []

    # Maintenance schedule ordering
    sched = datasets["maintenance_schedule"].copy()
    p_start = pd.to_datetime(sched["planned_start_dt"], errors="coerce")
    p_end = pd.to_datetime(sched["planned_end_dt"], errors="coerce")
    bad_sched = int((p_end < p_start).fillna(False).sum())
    results.append(
        QACheckResult(
            check_name="dates_maintenance_schedule_order",
            passed=bad_sched == 0,
            metric_value=bad_sched,
            details="planned_end_dt must be on or after planned_start_dt",
        )
    )

    # Exchange loop stage ordering (where populated)
    exch = datasets["exchange_loop"].copy()
    rem = pd.to_datetime(exch["removal_dt"], errors="coerce")
    due = pd.to_datetime(exch["core_due_dt"], errors="coerce")
    ship = pd.to_datetime(exch["return_ship_dt"], errors="coerce")
    recv = pd.to_datetime(exch["repair_received_dt"], errors="coerce")
    serv = pd.to_datetime(exch["serviceable_dt"], errors="coerce")

    bad_exch = int(
        (
            (due < rem).fillna(False)
            | (ship < rem).fillna(False)
            | (recv < ship).fillna(False)
            | (serv < recv).fillna(False)
        ).sum()
    )
    results.append(
        QACheckResult(
            check_name="dates_exchange_loop_order",
            passed=bad_exch == 0,
            metric_value=bad_exch,
            details="removal_dt <= core_due_dt / return_ship_dt <= repair_received_dt <= serviceable_dt",
        )
    )

    # Orders ordering
    ords = datasets["orders"].copy()
    o_dt = pd.to_datetime(ords["order_dt"], errors="coerce")
    pr_dt = pd.to_datetime(ords["promised_dt"], errors="coerce")
    ac_dt = pd.to_datetime(ords["actual_dt"], errors="coerce")
    bad_ord = int(((pr_dt < o_dt) | (ac_dt < o_dt)).fillna(False).sum())
    results.append(
        QACheckResult(
            check_name="dates_orders_order",
            passed=bad_ord == 0,
            metric_value=bad_ord,
            details="promised_dt and actual_dt must be on or after order_dt",
        )
    )

    # Receiving ordering
    rcp = datasets["receiving_log"].copy()
    r_dt = pd.to_datetime(rcp["received_dt"], errors="coerce")
    rel_dt = pd.to_datetime(rcp["release_dt"], errors="coerce")
    bad_rcp = int((rel_dt < r_dt).fillna(False).sum())
    results.append(
        QACheckResult(
            check_name="dates_receiving_order",
            passed=bad_rcp == 0,
            metric_value=bad_rcp,
            details="release_dt must be on or after received_dt",
        )
    )

    return results


def _check_planted_patterns(datasets: dict[str, pd.DataFrame]) -> list[QACheckResult]:
    results: list[QACheckResult] = []
    parts_df = datasets["part_master"]
    sched_df = datasets["maintenance_schedule"]
    demand_df = datasets["demand"]
    exch_df = datasets["exchange_loop"]
    stock_df = datasets["stock_snapshots"]
    rcp_df = datasets["receiving_log"]

    # Scale check: 40 aircraft, 400 parts
    n_ac = len(datasets["fleet"])
    n_pt = len(parts_df)
    results.append(
        QACheckResult(
            check_name="scale_fleet_and_parts",
            passed=(n_ac == NUM_AIRCRAFT) and (n_pt == NUM_PARTS),
            metric_value={"aircraft": n_ac, "parts": n_pt},
            details=f"Expected {NUM_AIRCRAFT} aircraft and {NUM_PARTS} parts",
        )
    )

    # Pattern 1: 10 problem part families with longer repair TAT
    prob_parts = parts_df[parts_df["problem_family_flag"]]
    norm_parts = parts_df[~parts_df["problem_family_flag"]]
    n_prob_families = prob_parts["part_family"].nunique()
    prob_tat_mean = float(prob_parts["std_repair_tat_days"].mean()) if not prob_parts.empty else 0.0
    norm_tat_mean = float(norm_parts["std_repair_tat_days"].mean()) if not norm_parts.empty else 0.0
    results.append(
        QACheckResult(
            check_name="pattern_10_problem_part_families",
            passed=(n_prob_families == NUM_PROBLEM_FAMILIES) and (prob_tat_mean > norm_tat_mean * 1.5),
            metric_value={
                "problem_families": n_prob_families,
                "problem_mean_tat_days": round(prob_tat_mean, 2),
                "normal_mean_tat_days": round(norm_tat_mean, 2),
            },
            details="10 problem part families must show substantially longer repair turnaround than normal families",
        )
    )

    # Pattern 2: One supplier with frequent missing certificates
    cert_by_sup = rcp_df.groupby("supplier_id", as_index=False)["certificate_missing_flag"].mean()
    top_sup_row = cert_by_sup.sort_values("certificate_missing_flag", ascending=False).iloc[0]
    other_mean = float(
        cert_by_sup[cert_by_sup["supplier_id"] != PROBLEM_CERT_SUPPLIER]["certificate_missing_flag"].mean()
    )
    prob_sup_rate = float(
        cert_by_sup.loc[cert_by_sup["supplier_id"] == PROBLEM_CERT_SUPPLIER, "certificate_missing_flag"].iloc[0]
    )
    results.append(
        QACheckResult(
            check_name="pattern_high_missing_cert_supplier",
            passed=(top_sup_row["supplier_id"] == PROBLEM_CERT_SUPPLIER) and (prob_sup_rate > other_mean * 4),
            metric_value={
                "problem_supplier": PROBLEM_CERT_SUPPLIER,
                "missing_cert_rate": round(prob_sup_rate, 4),
                "peer_mean_rate": round(other_mean, 4),
            },
            details=f"{PROBLEM_CERT_SUPPLIER} must have markedly higher missing-certificate rate than peer suppliers",
        )
    )

    # Pattern 3: Check-season demand peaks
    dem_with_dt = demand_df.copy()
    dem_with_dt["month"] = pd.to_datetime(dem_with_dt["required_dt"]).dt.month
    dem_with_dt["is_peak_month"] = dem_with_dt["month"].isin(CHECK_PEAK_MONTHS)
    peak_avg = float(dem_with_dt[dem_with_dt["is_peak_month"]].groupby("required_dt").size().mean())
    offpeak_avg = float(dem_with_dt[~dem_with_dt["is_peak_month"]].groupby("required_dt").size().mean())
    c_checks_in_peak = float(
        pd.to_datetime(sched_df[sched_df["check_type"] == "C_CHECK"]["planned_start_dt"])
        .dt.month.isin(CHECK_PEAK_MONTHS)
        .mean()
    )
    results.append(
        QACheckResult(
            check_name="pattern_check_season_peaks",
            passed=(peak_avg > offpeak_avg * 1.15) and (c_checks_in_peak > 0.70),
            metric_value={
                "peak_daily_demand_avg": round(peak_avg, 2),
                "offpeak_daily_demand_avg": round(offpeak_avg, 2),
                "c_check_peak_month_share": round(c_checks_in_peak, 3),
            },
            details="Maintenance check seasons must elevate C-check scheduling and daily part demand",
        )
    )

    # Pattern 4: ~5% stock mismatches
    mismatch_rate = float((stock_df["system_qty"] != stock_df["physical_qty"]).mean())
    results.append(
        QACheckResult(
            check_name="pattern_stock_mismatches_near_5pct",
            passed=abs(mismatch_rate - STOCK_MISMATCH_RATE) <= 0.025,
            metric_value=round(mismatch_rate, 4),
            details=f"Stock mismatch rate should sit near {STOCK_MISMATCH_RATE:.0%}",
        )
    )

    # Pattern 5: Slow return lane
    exch_with_lag = exch_df.copy()
    rem_dt = pd.to_datetime(exch_with_lag["removal_dt"], errors="coerce")
    ship_dt = pd.to_datetime(exch_with_lag["return_ship_dt"], errors="coerce")
    exch_with_lag["ship_lag_days"] = (ship_dt - rem_dt).dt.days
    exch_with_lag["is_slow_lane"] = exch_with_lag["return_lane"].isin(SLOW_RETURN_LANE_ROUTES)

    slow_lag = float(exch_with_lag.loc[exch_with_lag["is_slow_lane"], "ship_lag_days"].dropna().mean())
    fast_lag = float(exch_with_lag.loc[~exch_with_lag["is_slow_lane"], "ship_lag_days"].dropna().mean())
    results.append(
        QACheckResult(
            check_name="pattern_slow_return_lane",
            passed=slow_lag > fast_lag * 1.5,
            metric_value={
                "slow_lane_avg_ship_lag_days": round(slow_lag, 2),
                "standard_lane_avg_ship_lag_days": round(fast_lag, 2),
            },
            details="Slow return lanes must exhibit longer return shipment lag than standard/fast lanes",
        )
    )

    return results


def run_all_qa_checks(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    required_tables = {
        "fleet",
        "maintenance_schedule",
        "part_master",
        "demand",
        "exchange_loop",
        "stock_snapshots",
        "receiving_log",
        "orders",
    }
    missing = sorted(required_tables - set(datasets.keys()))
    if missing:
        raise ValueError(f"Missing required tables for QA checks: {missing}")

    all_results: list[QACheckResult] = []
    all_results.extend(_check_referential_integrity(datasets))
    all_results.extend(_check_date_ordering(datasets))
    all_results.extend(_check_planted_patterns(datasets))

    return pd.DataFrame(
        [
            {
                "check_name": r.check_name,
                "passed": r.passed,
                "metric_value": str(r.metric_value),
                "details": r.details,
            }
            for r in all_results
        ]
    )


if __name__ == "__main__":
    from config.settings import DATA_RAW_DIR

    loaded = {
        name: pd.read_csv(DATA_RAW_DIR / f"{name}.csv")
        for name in [
            "fleet",
            "maintenance_schedule",
            "part_master",
            "demand",
            "exchange_loop",
            "stock_snapshots",
            "receiving_log",
            "orders",
        ]
    }
    qa_df = run_all_qa_checks(loaded)
    print(qa_df.to_string(index=False))