from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import AS_OF_DATE, PROBLEM_CERT_SUPPLIER


def generate_action_recommendations(
    datasets: dict[str, pd.DataFrame],
    watchlist_df: pd.DataFrame,
    as_of_date: str = AS_OF_DATE,
) -> pd.DataFrame:
    """Generate structured onsite recommendations: Action, Where, Owner, and Impact to quantify."""
    as_of_ts = pd.Timestamp(as_of_date)
    parts_df = datasets["part_master"].copy()
    exch_df = datasets["exchange_loop"].copy()
    stock_df = datasets["stock_snapshots"].copy()
    rcp_df = datasets["receiving_log"].copy()
    demand_df = datasets["demand"].copy()

    recs: list[dict[str, object]] = []

    # 1. Raise buffer on the top 10 problem part families
    prob_fam_stats = (
        parts_df[parts_df["problem_family_flag"]]
        .groupby("part_family", as_index=False)
        .agg(
            parts_count=("part_id", "count"),
            avg_tat_days=("std_repair_tat_days", "mean"),
            avg_unit_cost_aed=("unit_cost_aed", "mean"),
        )
        .sort_values("avg_tat_days", ascending=False)
        .head(10)
    )
    if not prob_fam_stats.empty:
        top_fams = ", ".join(prob_fam_stats["part_family"].head(5).tolist())
        prob_part_ids = set(parts_df[parts_df["problem_family_flag"]]["part_id"])
        prob_delays = demand_df[demand_df["part_id"].isin(prob_part_ids) & (demand_df["delay_minutes"] > 0)]
        delay_days_avoided = round(float(prob_delays["delay_minutes"].sum()) / 1440.0 * 0.35, 1)
        extra_holding_aed = round(float(prob_fam_stats["avg_unit_cost_aed"].mean()) * 0.15 * 10, 2)
        recs.append(
            {
                "priority": 1,
                "action": f"Raise safety buffer & min/max targets on top 10 problem part families ({top_fams}, ...)",
                "where": "Customer store (AUH_MAIN_STORE & AUH_LINE_HOLD) — 10 problem families",
                "owner": "Onsite Supply Chain Specialist, Asset Manager",
                "impact_to_quantify": (
                    f"~{delay_days_avoided} delay-days avoided; est. AED {extra_holding_aed:,.2f} incremental holding cost"
                ),
            }
        )

    # 2. Escalate returns older than 30 days and correct status
    open_exch = exch_df[exch_df["is_open"]].copy()
    if not open_exch.empty:
        open_exch["age_days"] = (as_of_ts - pd.to_datetime(open_exch["removal_dt"], errors="coerce")).dt.days
        over_30 = open_exch[open_exch["age_days"] > 30].merge(
            parts_df[["part_id", "unit_cost_aed"]], on="part_id", how="left"
        )
        lane_counts = over_30["return_lane"].value_counts()
        slowest_lane = str(lane_counts.index[0]) if not lane_counts.empty else "LANE-EU-SLOW"
        n_over_30 = int(len(over_30))
        cycle_reduction_days = round(float(over_30["age_days"].mean()) * 0.25, 1) if n_over_30 > 0 else 0.0
        pool_freed_units = max(1, int(round(n_over_30 * 0.40)))
        recs.append(
            {
                "priority": 2,
                "action": "Escalate open rotable returns > 30 days and reconcile repair/return status in system",
                "where": f"Return lane with longest ageing ({slowest_lane}; {n_over_30} open items > 30d)",
                "owner": "Onsite Supply Chain Specialist, Repair Partner",
                "impact_to_quantify": (
                    f"~{cycle_reduction_days}d cycle-time reduction; ~{pool_freed_units} pool units freed"
                ),
            }
        )

    # 3. Require certificates before dispatch from the problem supplier
    if not rcp_df.empty:
        sup_ncr = (
            rcp_df.groupby("supplier_id", as_index=False)
            .agg(
                missing_cert_rate=("certificate_missing_flag", "mean"),
                ncr_count=("certificate_missing_flag", lambda s: int((s == 1).sum())),
            )
            .sort_values("missing_cert_rate", ascending=False)
        )
        top_sup = str(sup_ncr.iloc[0]["supplier_id"]) if not sup_ncr.empty else PROBLEM_CERT_SUPPLIER
        top_rate = float(sup_ncr.iloc[0]["missing_cert_rate"]) if not sup_ncr.empty else 0.0
        ncr_cnt = int(sup_ncr.iloc[0]["ncr_count"]) if not sup_ncr.empty else 0
        recs.append(
            {
                "priority": 3,
                "action": "Enforce mandatory airworthiness certificate (8130-3 / Form 1) verification prior to dispatch",
                "where": f"Problem supplier ({top_sup} — {top_rate:.1%} missing-cert rate across {ncr_cnt} receipts)",
                "owner": "Supplier Management",
                "impact_to_quantify": (
                    f"Drop missing-cert rate from {top_rate:.1%} toward <2.0% peer baseline; avoid quarantine holds"
                ),
            }
        )

    # 4. Recount lines with biggest system and physical gaps
    if not stock_df.empty:
        latest_s = (
            stock_df[pd.to_datetime(stock_df["snapshot_dt"], errors="coerce") <= as_of_ts]
            .sort_values("snapshot_dt")
            .groupby(["part_id", "store_location"], as_index=False)
            .last()
            .merge(parts_df[["part_id", "unit_cost_aed"]], on="part_id", how="left")
        )
        latest_s["gap_qty"] = (latest_s["system_qty"] - latest_s["physical_qty"]).abs()
        latest_s["gap_val_aed"] = latest_s["gap_qty"] * latest_s["unit_cost_aed"]
        store_gaps = (
            latest_s.groupby("store_location", as_index=False)
            .agg(mismatch_lines=("gap_qty", lambda s: int((s > 0).sum())), gap_val_aed=("gap_val_aed", "sum"))
            .sort_values("gap_val_aed", ascending=False)
        )
        worst_store = str(store_gaps.iloc[0]["store_location"]) if not store_gaps.empty else "AUH_MAIN_STORE"
        worst_lines = int(store_gaps.iloc[0]["mismatch_lines"]) if not store_gaps.empty else 0
        recs.append(
            {
                "priority": 4,
                "action": "Execute cycle recount and system stock adjustment on largest system-vs.-physical variance lines",
                "where": f"Stores with lowest accuracy ({worst_store}; {worst_lines} mismatched lines)",
                "owner": "Customer Stores, Onsite Supply Chain Specialist",
                "impact_to_quantify": "Lift stock accuracy from ~95% toward >=99% target; eliminate phantom-stock slips",
            }
        )

    # 5. Pre-kit parts for next 4 weeks of checks
    w4 = watchlist_df[watchlist_df["horizon_days"] == 28] if not watchlist_df.empty else pd.DataFrame()
    at_risk_w4 = w4[w4["risk_tier"].isin(["HIGH_RISK", "MEDIUM_RISK"])] if not w4.empty else pd.DataFrame()
    n_at_risk = int(at_risk_w4["part_id"].nunique()) if not at_risk_w4.empty else 0
    recs.append(
        {
            "priority": 5,
            "action": "Pre-kit and stage parts for next 4 weeks (28 days) of scheduled maintenance checks",
            "where": f"4-week Shortage Watchlist items ({n_at_risk} elevated-risk parts across upcoming check slots)",
            "owner": "Maintenance Planning, PMO",
            "impact_to_quantify": "Gain +4% to +8% task fill rate on scheduled A/C checks; reduce last-minute expedites",
        }
    )

    # 6. Review dead stock for redeployment or return
    if not stock_df.empty:
        cutoff_dead = as_of_ts - pd.Timedelta(days=180)
        recent_issued = set(
            demand_df.loc[
                (demand_df["qty_issued"] > 0) & (pd.to_datetime(demand_df["required_dt"], errors="coerce") >= cutoff_dead),
                "part_id",
            ]
        )
        latest_inv = (
            stock_df[pd.to_datetime(stock_df["snapshot_dt"], errors="coerce") <= as_of_ts]
            .sort_values("snapshot_dt")
            .groupby(["part_id", "store_location"], as_index=False)
            .last()
            .merge(parts_df[["part_id", "criticality_tier", "unit_cost_aed"]], on="part_id", how="left")
        )
        dead_inv = latest_inv[~latest_inv["part_id"].isin(recent_issued)].copy()
        dead_inv["val_aed"] = dead_inv["physical_qty"] * dead_inv["unit_cost_aed"]
        top_dead_classes = (
            dead_inv.groupby("criticality_tier", as_index=False)["val_aed"]
            .sum()
            .sort_values("val_aed", ascending=False)
        )
        top_class = str(top_dead_classes.iloc[0]["criticality_tier"]) if not top_dead_classes.empty else "STANDARD"
        releasable_aed = round(float(dead_inv["val_aed"].sum()) * 0.30, 2) if not dead_inv.empty else 0.0
        recs.append(
            {
                "priority": 6,
                "action": "Audit 180-day zero-movement inventory for fleet redeployment, pool return, or contract rebalance",
                "where": f"High dead-stock part classes ({top_class} & low-velocity spares)",
                "owner": "Asset Manager",
                "impact_to_quantify": f"Est. AED {releasable_aed:,.2f} working capital released/redeployed",
            }
        )

    return pd.DataFrame(recs)