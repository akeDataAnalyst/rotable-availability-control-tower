from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import poisson

from config.settings import (
    AS_OF_DATE,
    CHECK_PEAK_MONTHS,
    DATA_PROCESSED_DIR,
    FORECAST_HORIZONS_DAYS,
)


def _estimate_daily_defect_rates(
    demand_df: pd.DataFrame,
    parts_df: pd.DataFrame,
    as_of_date: str = AS_OF_DATE,
) -> pd.DataFrame:
    """Estimate daily defect arrival rate (lambda) per part from historical demand + part_master prior."""
    as_of_ts = pd.Timestamp(as_of_date)
    hist_dem = demand_df[pd.to_datetime(demand_df["required_dt"], errors="coerce") <= as_of_ts].copy()
    defect_dem = hist_dem[hist_dem["demand_type"].isin(["UNSCHEDULED_DEFECT", "AOG_DEFECT"])]

    if defect_dem.empty:
        obs_grp = pd.DataFrame(columns=["part_id", "hist_defect_qty", "peak_defect_qty", "nonpeak_defect_qty"])
    else:
        defect_dem["is_peak"] = pd.to_datetime(defect_dem["required_dt"]).dt.month.isin(CHECK_PEAK_MONTHS)
        obs_grp = (
            defect_dem.groupby("part_id", as_index=False)
            .agg(
                hist_defect_qty=("qty_required", "sum"),
                peak_defect_qty=("qty_required", lambda s: float(s[defect_dem.loc[s.index, "is_peak"]].sum())),
                nonpeak_defect_qty=("qty_required", lambda s: float(s[~defect_dem.loc[s.index, "is_peak"]].sum())),
            )
        )

    if hist_dem.empty:
        span_days = 548.0
        peak_days = 180.0
        nonpeak_days = 368.0
    else:
        req_dates = pd.to_datetime(hist_dem["required_dt"], errors="coerce").dropna()
        span_days = max(30.0, float((as_of_ts - req_dates.min()).days + 1))
        all_days = pd.date_range(req_dates.min(), as_of_ts, freq="D")
        peak_days = max(10.0, float(all_days.month.isin(CHECK_PEAK_MONTHS).sum()))
        nonpeak_days = max(10.0, float((~all_days.month.isin(CHECK_PEAK_MONTHS)).sum()))

    merged = parts_df.merge(obs_grp, on="part_id", how="left").fillna(
        {"hist_defect_qty": 0.0, "peak_defect_qty": 0.0, "nonpeak_defect_qty": 0.0}
    )

    obs_daily_rate = merged["hist_defect_qty"] / span_days
    prior_daily_rate = merged["daily_defect_rate"].astype(float)
    merged["lambda_daily"] = np.maximum(0.0005, 0.65 * obs_daily_rate + 0.35 * prior_daily_rate)

    peak_rate = merged["peak_defect_qty"] / peak_days
    nonpeak_rate = merged["nonpeak_defect_qty"] / nonpeak_days
    raw_ratio = np.where(nonpeak_rate > 0.0001, peak_rate / nonpeak_rate, 1.25)
    merged["peak_season_multiplier"] = np.clip(raw_ratio, 1.0, 2.2)

    return merged


def _compute_scheduled_check_demand(
    sched_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    parts_df: pd.DataFrame,
    as_of_date: str = AS_OF_DATE,
    horizon_days: int = 28,
) -> pd.DataFrame:
    """Project planned maintenance check part requirements across upcoming check slots."""
    as_of_ts = pd.Timestamp(as_of_date)
    horizon_end_ts = as_of_ts + pd.Timedelta(days=horizon_days)

    planned_hist = demand_df[demand_df["demand_type"] == "PLANNED_CHECK"].merge(
        sched_df[["task_id", "check_type"]], on="task_id", how="left"
    )
    if planned_hist.empty:
        avg_by_check = {"C_CHECK": 1.5, "A_CHECK": 0.6, "LINE": 0.2}
    else:
        total_tasks_by_check = sched_df.groupby("check_type")["task_id"].nunique().to_dict()
        qty_by_check = planned_hist.groupby("check_type")["qty_required"].sum().to_dict()
        avg_by_check = {
            ct: float(qty_by_check.get(ct, 0.0)) / max(1, int(total_tasks_by_check.get(ct, 1)))
            for ct in ["C_CHECK", "A_CHECK", "LINE"]
        }

    sched_dates = pd.to_datetime(sched_df["planned_start_dt"], errors="coerce")
    upcoming = sched_df[(sched_dates > as_of_ts) & (sched_dates <= horizon_end_ts)].copy()

    if upcoming.empty:
        hist_span = max(30.0, float((sched_dates.max() - sched_dates.min()).days + 1))
        slot_counts = sched_df["check_type"].value_counts().to_dict()
        expected_slots = {
            ct: float(slot_counts.get(ct, 0)) * (horizon_days / hist_span)
            for ct in ["C_CHECK", "A_CHECK", "LINE"]
        }
        upcoming_c = expected_slots["C_CHECK"]
        upcoming_a = expected_slots["A_CHECK"]
        upcoming_l = expected_slots["LINE"]
        slots_in_window = int(round(upcoming_c + upcoming_a + upcoming_l))
        peak_slots_in_window = int(round(upcoming_c * 0.75))
    else:
        upcoming_c = float((upcoming["check_type"] == "C_CHECK").sum())
        upcoming_a = float((upcoming["check_type"] == "A_CHECK").sum())
        upcoming_l = float((upcoming["check_type"] == "LINE").sum())
        slots_in_window = int(len(upcoming))
        peak_slots_in_window = int(
            pd.to_datetime(upcoming["planned_start_dt"]).dt.month.isin(CHECK_PEAK_MONTHS).sum()
        )

    base_check_unit_demand = (
        upcoming_c * avg_by_check.get("C_CHECK", 1.5)
        + upcoming_a * avg_by_check.get("A_CHECK", 0.6)
        + upcoming_l * avg_by_check.get("LINE", 0.2)
    )

    out = parts_df[["part_id", "is_rotable", "problem_family_flag"]].copy()
    type_factor = np.where(out["is_rotable"], 0.45, 1.35)
    fam_factor = np.where(out["problem_family_flag"], 1.30, 1.00)
    out["planned_check_demand"] = np.round(base_check_unit_demand * type_factor * fam_factor * 0.12, 2)
    out["upcoming_check_slots"] = slots_in_window
    out["upcoming_peak_slots"] = peak_slots_in_window
    return out


def _compute_inbound_supply(
    orders_df: pd.DataFrame,
    exchange_df: pd.DataFrame,
    as_of_date: str = AS_OF_DATE,
    horizon_days: int = 28,
) -> pd.DataFrame:
    """Sum open orders and open rotable exchanges expected to arrive within horizon_days."""
    as_of_ts = pd.Timestamp(as_of_date)
    horizon_end_ts = as_of_ts + pd.Timedelta(days=horizon_days)

    ords = orders_df.copy()
    ords["actual_dt_ts"] = pd.to_datetime(ords["actual_dt"], errors="coerce")
    ords["promised_dt_ts"] = pd.to_datetime(ords["promised_dt"], errors="coerce")
    ords["eta_ts"] = np.where(
        ords["actual_dt_ts"].notna() & (ords["actual_dt_ts"] > as_of_ts),
        ords["actual_dt_ts"],
        ords["promised_dt_ts"],
    )
    ords["eta_ts"] = pd.to_datetime(ords["eta_ts"], errors="coerce")
    open_ords = ords[(ords["eta_ts"] > as_of_ts) & (ords["eta_ts"] <= horizon_end_ts)]
    ord_in = (
        open_ords.groupby("part_id", as_index=False)["qty_ordered"]
        .sum()
        .rename(columns={"qty_ordered": "inbound_order_qty"})
    )

    exch = exchange_df[exchange_df["is_open"]].copy()
    if exch.empty:
        exch_in = pd.DataFrame(columns=["part_id", "inbound_exchange_qty"])
    else:
        exch["serv_dt_ts"] = pd.to_datetime(exch["serviceable_dt"], errors="coerce")
        exch_due = exch[(exch["serv_dt_ts"] > as_of_ts) & (exch["serv_dt_ts"] <= horizon_end_ts)]
        exch_in = (
            exch_due.groupby("part_id", as_index=False)
            .size()
            .rename(columns={"size": "inbound_exchange_qty"})
        )

    inbound = ord_in.merge(exch_in, on="part_id", how="outer").fillna(
        {"inbound_order_qty": 0.0, "inbound_exchange_qty": 0.0}
    )
    inbound["inbound_supply_qty"] = inbound["inbound_order_qty"] + inbound["inbound_exchange_qty"]
    return inbound[["part_id", "inbound_supply_qty"]]


def forecast_shortage_risk(
    datasets: dict[str, pd.DataFrame],
    as_of_date: str = AS_OF_DATE,
    horizons_days: Optional[list[int]] = None,
) -> pd.DataFrame:
    """Score 4-8 week part shortage risk combining scheduled check demand and Poisson defect demand."""
    if horizons_days is None:
        horizons_days = FORECAST_HORIZONS_DAYS

    parts_df = datasets["part_master"].copy()
    sched_df = datasets["maintenance_schedule"].copy()
    demand_df = datasets["demand"].copy()
    stock_df = datasets["stock_snapshots"].copy()
    orders_df = datasets["orders"].copy()
    exchange_df = datasets["exchange_loop"].copy()

    as_of_ts = pd.Timestamp(as_of_date)

    s_valid = stock_df[pd.to_datetime(stock_df["snapshot_dt"], errors="coerce") <= as_of_ts].copy()
    if s_valid.empty:
        latest_stock = pd.DataFrame(
            columns=["part_id", "serviceable_stock_qty", "quarantined_qty", "contract_min_qty"]
        )
    else:
        s_valid["usable_qty"] = np.maximum(0, s_valid["physical_qty"] - s_valid["quarantined_qty"])
        latest_stock = (
            s_valid.sort_values("snapshot_dt")
            .groupby("part_id", as_index=False)
            .last()[["part_id", "usable_qty", "quarantined_qty", "contract_min_qty"]]
            .rename(columns={"usable_qty": "serviceable_stock_qty"})
        )

    rate_df = _estimate_daily_defect_rates(demand_df, parts_df, as_of_date=as_of_date)
    all_horizon_rows: list[pd.DataFrame] = []

    for h_days in horizons_days:
        weeks = int(round(h_days / 7.0))
        check_df = _compute_scheduled_check_demand(
            sched_df=sched_df,
            demand_df=demand_df,
            parts_df=parts_df,
            as_of_date=as_of_date,
            horizon_days=h_days,
        )
        inbound_df = _compute_inbound_supply(
            orders_df=orders_df,
            exchange_df=exchange_df,
            as_of_date=as_of_date,
            horizon_days=h_days,
        )

        df = (
            rate_df.merge(check_df, on=["part_id", "is_rotable", "problem_family_flag"], how="left")
            .merge(latest_stock, on="part_id", how="left")
            .merge(inbound_df, on="part_id", how="left")
            .fillna(
                {
                    "planned_check_demand": 0.0,
                    "upcoming_check_slots": 0,
                    "upcoming_peak_slots": 0,
                    "serviceable_stock_qty": 0.0,
                    "quarantined_qty": 0.0,
                    "inbound_supply_qty": 0.0,
                }
            )
        )

        peak_share = np.where(
            df["upcoming_check_slots"] > 0,
            df["upcoming_peak_slots"] / np.maximum(1, df["upcoming_check_slots"]),
            0.35,
        )
        seasonal_mult = 1.0 + peak_share * (df["peak_season_multiplier"] - 1.0)

        df["horizon_days"] = h_days
        df["horizon_weeks"] = weeks
        df["expected_defect_demand"] = np.round(df["lambda_daily"] * h_days * seasonal_mult, 2)
        df["total_projected_demand"] = np.round(df["planned_check_demand"] + df["expected_defect_demand"], 2)

        available_for_defects = (
            df["serviceable_stock_qty"] + df["inbound_supply_qty"] - df["planned_check_demand"]
        )
        df["net_buffer_after_demand"] = np.round(available_for_defects - df["expected_defect_demand"], 2)

        floor_avail = np.floor(available_for_defects).astype(int)
        mu = np.maximum(0.01, df["expected_defect_demand"].to_numpy())
        shortage_probs = np.where(
            floor_avail < 0,
            1.0,
            1.0 - poisson.cdf(floor_avail, mu=mu),
        )
        df["shortage_probability"] = np.round(np.clip(shortage_probs, 0.0, 1.0), 4)
        df["projected_shortage_qty"] = np.round(np.maximum(0.0, -df["net_buffer_after_demand"]), 2)
        df["expected_exposure_aed"] = np.round(
            df["shortage_probability"] * np.maximum(1.0, df["projected_shortage_qty"]) * df["unit_cost_aed"],
            2,
        )

        df["risk_tier"] = np.select(
            [
                (df["shortage_probability"] >= 0.65) | (df["net_buffer_after_demand"] < -1.0),
                (df["shortage_probability"] >= 0.30) | (df["net_buffer_after_demand"] < 0.0),
            ],
            ["HIGH_RISK", "MEDIUM_RISK"],
            default="LOW_RISK",
        )

        all_horizon_rows.append(df)

    result = pd.concat(all_horizon_rows, ignore_index=True)
    result = result.sort_values(
        ["horizon_days", "shortage_probability", "expected_exposure_aed"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    return result


def build_and_save_risk_outputs(
    datasets: dict[str, pd.DataFrame],
    output_dir: Path = DATA_PROCESSED_DIR,
    as_of_date: str = AS_OF_DATE,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    watchlist_df = forecast_shortage_risk(datasets=datasets, as_of_date=as_of_date)
    watchlist_df.to_csv(output_dir / "shortage_watchlist.csv", index=False)
    return watchlist_df