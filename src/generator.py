from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from config.settings import (
    AS_OF_DATE,
    CHECK_PEAK_MONTHS,
    DAMAGED_RECEIPT_RATE,
    DATA_RAW_DIR,
    NORMAL_CERT_MISSING_RATE,
    NUM_AIRCRAFT,
    NUM_PART_FAMILIES,
    NUM_PARTS,
    NUM_PROBLEM_FAMILIES,
    NUM_SUPPLIERS,
    PROBLEM_CERT_MISSING_RATE,
    PROBLEM_CERT_SUPPLIER,
    RANDOM_SEED,
    SIMULATION_DAYS,
    SLOW_RETURN_LANE_ROUTES,
    START_DATE,
    STOCK_MISMATCH_RATE,
)


def _generate_fleet(rng: np.random.Generator, n_aircraft: int = NUM_AIRCRAFT) -> pd.DataFrame:
    fleet_types = ["B787-9", "B787-10", "B777-300ER", "B737-8"]
    type_weights = [0.35, 0.25, 0.25, 0.15]
    chosen_types = rng.choice(fleet_types, size=n_aircraft, p=type_weights)
    in_service_offsets = rng.integers(365, 2500, size=n_aircraft)
    start_ts = pd.Timestamp(START_DATE)

    rows = []
    for idx in range(n_aircraft):
        tail_num = f"AC-{idx + 1:02d}"
        ac_type = str(chosen_types[idx])
        rows.append(
            {
                "tail_id": tail_num,
                "aircraft_type": ac_type,
                "home_station": "AUH",
                "in_service_date": (start_ts - pd.Timedelta(days=int(in_service_offsets[idx]))).strftime("%Y-%m-%d"),
            }
        )
    return pd.DataFrame(rows)


def _generate_part_master(
    rng: np.random.Generator,
    n_parts: int = NUM_PARTS,
    n_families: int = NUM_PART_FAMILIES,
    n_problem_families: int = NUM_PROBLEM_FAMILIES,
) -> pd.DataFrame:
    domains = ["AVIONICS", "HYDRAULICS", "LANDING_GEAR", "PNEUMATICS", "CABIN_GALLEY", "ACTUATION"]
    families = [f"FAM-{i + 1:02d}_{domains[i % len(domains)]}" for i in range(n_families)]
    problem_families = set(families[:n_problem_families])

    criticality_tiers = ["AOG_CRITICAL", "FLIGHT_SAFETY", "SCHEDULE_IMPACT", "STANDARD"]
    crit_probs = [0.20, 0.25, 0.35, 0.20]

    rows = []
    for i in range(n_parts):
        part_id = f"PN-{1000 + i}"
        fam = str(rng.choice(families))
        is_problem_fam = fam in problem_families
        is_rotable = bool(rng.random() < (0.55 if is_problem_fam else 0.32))
        crit = str(rng.choice(criticality_tiers, p=crit_probs))

        if is_rotable:
            unit_cost = float(np.round(rng.uniform(55_000, 420_000), 2))
            c_min = int(rng.integers(2, 8))
            c_max = c_min + int(rng.integers(4, 10))
            tat_days = int(rng.integers(35, 76)) if is_problem_fam else int(rng.integers(8, 19))
        else:
            unit_cost = float(np.round(rng.uniform(150, 8_500), 2))
            c_min = int(rng.integers(15, 60))
            c_max = c_min + int(rng.integers(30, 120))
            tat_days = int(rng.integers(20, 45)) if is_problem_fam else int(rng.integers(3, 12))

        base_daily_defect = (
            float(rng.uniform(0.012, 0.035)) if is_problem_fam else float(rng.uniform(0.002, 0.014))
        )

        rows.append(
            {
                "part_id": part_id,
                "part_family": fam,
                "is_rotable": is_rotable,
                "criticality_tier": crit,
                "unit_cost_aed": unit_cost,
                "contract_min_qty": c_min,
                "contract_max_qty": c_max,
                "std_repair_tat_days": tat_days,
                "problem_family_flag": is_problem_fam,
                "daily_defect_rate": round(base_daily_defect, 5),
            }
        )
    return pd.DataFrame(rows)


def _generate_maintenance_schedule(
    rng: np.random.Generator,
    fleet_df: pd.DataFrame,
    n_days: int = SIMULATION_DAYS,
) -> pd.DataFrame:
    start_ts = pd.Timestamp(START_DATE)
    all_dates = pd.date_range(start_ts, periods=n_days, freq="D")
    rows = []
    task_counter = 1

    for _, ac in fleet_df.iterrows():
        tail_id = ac["tail_id"]
        ac_type = ac["aircraft_type"]

        # C-checks clustered during check-season peak months
        peak_dates = [d for d in all_dates if d.month in CHECK_PEAK_MONTHS]
        c_check_dates = sorted(
            pd.to_datetime(rng.choice(peak_dates, size=int(rng.integers(2, 4)), replace=False))
        )
        for dt in c_check_dates:
            dur = int(rng.integers(5, 10))
            rows.append(
                {
                    "task_id": f"WO-{task_counter:06d}",
                    "tail_id": tail_id,
                    "aircraft_type": ac_type,
                    "check_type": "C_CHECK",
                    "planned_start_dt": dt.strftime("%Y-%m-%d"),
                    "planned_end_dt": (dt + pd.Timedelta(days=dur)).strftime("%Y-%m-%d"),
                    "actual_start_dt": dt.strftime("%Y-%m-%d"),
                    "status": "COMPLETED",
                }
            )
            task_counter += 1

        # A-checks roughly every ~45-65 days
        cur_a = start_ts + pd.Timedelta(days=int(rng.integers(10, 45)))
        end_ts = start_ts + pd.Timedelta(days=n_days)
        while cur_a < end_ts:
            dur = int(rng.integers(1, 3))
            rows.append(
                {
                    "task_id": f"WO-{task_counter:06d}",
                    "tail_id": tail_id,
                    "aircraft_type": ac_type,
                    "check_type": "A_CHECK",
                    "planned_start_dt": cur_a.strftime("%Y-%m-%d"),
                    "planned_end_dt": (cur_a + pd.Timedelta(days=dur)).strftime("%Y-%m-%d"),
                    "actual_start_dt": cur_a.strftime("%Y-%m-%d"),
                    "status": "COMPLETED",
                }
            )
            task_counter += 1
            cur_a += pd.Timedelta(days=int(rng.integers(45, 66)))

        # Line checks (~1 per 10-16 days per aircraft)
        line_dates = sorted(pd.to_datetime(rng.choice(all_dates, size=int(rng.integers(35, 55)), replace=False)))
        for dt in line_dates:
            rows.append(
                {
                    "task_id": f"WO-{task_counter:06d}",
                    "tail_id": tail_id,
                    "aircraft_type": ac_type,
                    "check_type": "LINE",
                    "planned_start_dt": dt.strftime("%Y-%m-%d"),
                    "planned_end_dt": dt.strftime("%Y-%m-%d"),
                    "actual_start_dt": dt.strftime("%Y-%m-%d"),
                    "status": "COMPLETED",
                }
            )
            task_counter += 1

    sched_df = pd.DataFrame(rows).sort_values(["planned_start_dt", "task_id"]).reset_index(drop=True)
    return sched_df


def _generate_demand_orders_receiving_exchange(
    rng: np.random.Generator,
    fleet_df: pd.DataFrame,
    parts_df: pd.DataFrame,
    sched_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    suppliers = [f"SUP-{i + 1:02d}" for i in range(NUM_SUPPLIERS)]
    lanes = ["LANE-GCC-FAST", "LANE-EU-STD", "LANE-EU-SLOW", "LANE-ASIA-SLOW"]
    lane_probs = [0.25, 0.35, 0.22, 0.18]

    part_ids = parts_df["part_id"].to_numpy()
    rotables_df = parts_df[parts_df["is_rotable"]].reset_index(drop=True)
    rotable_ids = rotables_df["part_id"].to_numpy()
    part_lookup = parts_df.set_index("part_id").to_dict("index")
    tail_ids = fleet_df["tail_id"].to_numpy()

    as_of_ts = pd.Timestamp(AS_OF_DATE)
    start_ts = pd.Timestamp(START_DATE)

    demand_rows = []
    order_rows = []
    receipt_rows = []
    exchange_rows = []

    demand_seq = 1
    order_seq = 1
    receipt_seq = 1
    exch_seq = 1

    delay_causes = [
        "MISSING_CERT_HOLD",
        "LATE_CORE_RETURN",
        "SYSTEM_STOCK_MISMATCH",
        "SUPPLIER_LATE_DELIVERY",
        "DAMAGED_RECEIPT",
        "UNFORECASTED_DEFECT",
    ]
    cause_weights = [0.22, 0.24, 0.15, 0.16, 0.08, 0.15]

    for _, task in sched_df.iterrows():
        req_dt = pd.Timestamp(task["planned_start_dt"])
        is_peak = req_dt.month in CHECK_PEAK_MONTHS
        check_type = task["check_type"]

        if check_type == "C_CHECK":
            n_items = int(rng.integers(6, 13)) * (2 if is_peak else 1)
        elif check_type == "A_CHECK":
            n_items = int(rng.integers(2, 6))
        else:
            n_items = int(rng.integers(1, 3))

        chosen_parts = rng.choice(part_ids, size=n_items, replace=False)
        for pid in chosen_parts:
            p_info = part_lookup[pid]
            if check_type in {"C_CHECK", "A_CHECK"} and rng.random() < 0.72:
                d_type = "PLANNED_CHECK"
            else:
                d_type = (
                    "AOG_DEFECT"
                    if (p_info["criticality_tier"] == "AOG_CRITICAL" and rng.random() < 0.28)
                    else "UNSCHEDULED_DEFECT"
                )

            qty_req = int(rng.integers(1, 3)) if p_info["is_rotable"] else int(rng.integers(1, 8))
            shortage_prob = 0.24 if p_info["problem_family_flag"] else 0.08
            if is_peak:
                shortage_prob = min(0.55, shortage_prob + 0.08)

            has_shortage = bool(rng.random() < shortage_prob)
            if has_shortage:
                qty_iss = int(rng.integers(0, max(1, qty_req)))
                delay_mins = int(rng.integers(120, 4320))
                cause = str(rng.choice(delay_causes, p=cause_weights))
                actual_start = (req_dt + pd.Timedelta(minutes=delay_mins)).strftime("%Y-%m-%d")
                status = "DELAYED_MATERIAL"
            else:
                qty_iss = qty_req
                delay_mins = 0
                cause = "NONE"
                actual_start = task["actual_start_dt"]
                status = "COMPLETED"

            demand_rows.append(
                {
                    "demand_id": f"DEM-{demand_seq:07d}",
                    "task_id": task["task_id"],
                    "tail_id": task["tail_id"],
                    "part_id": pid,
                    "demand_type": d_type,
                    "required_dt": req_dt.strftime("%Y-%m-%d"),
                    "issued_dt": actual_start if qty_iss > 0 else "",
                    "qty_required": qty_req,
                    "qty_issued": qty_iss,
                    "delay_minutes": delay_mins,
                    "delay_cause": cause,
                    "task_status": status,
                }
            )
            demand_seq += 1

            # Generate replenishment/repair order & receiving record on shortages or periodic restocks
            if has_shortage or rng.random() < 0.14:
                sup_id = str(rng.choice(suppliers))
                o_type = "RO_REPAIR" if p_info["is_rotable"] else "PO_PURCHASE"
                expedite = int(has_shortage or (d_type == "AOG_DEFECT") or (rng.random() < 0.10))
                lead_days = int(rng.integers(4, 15)) if expedite else int(rng.integers(12, 35))
                if p_info["problem_family_flag"] and o_type == "RO_REPAIR":
                    lead_days += int(p_info["std_repair_tat_days"] * 0.5)

                order_dt = max(start_ts, req_dt - pd.Timedelta(days=int(rng.integers(5, 25))))
                promised_dt = order_dt + pd.Timedelta(days=lead_days)
                late_slip = (
                    int(rng.integers(0, 18))
                    if (rng.random() < (0.35 if p_info["problem_family_flag"] else 0.12))
                    else int(rng.integers(-2, 4))
                )
                actual_dt = min(as_of_ts, promised_dt + pd.Timedelta(days=late_slip))
                surcharge = float(np.round(p_info["unit_cost_aed"] * (0.08 if expedite else 0.0), 2))

                order_id = f"ORD-{order_seq:07d}"
                order_rows.append(
                    {
                        "order_id": order_id,
                        "part_id": pid,
                        "supplier_id": sup_id,
                        "order_type": o_type,
                        "order_dt": order_dt.strftime("%Y-%m-%d"),
                        "promised_dt": promised_dt.strftime("%Y-%m-%d"),
                        "actual_dt": actual_dt.strftime("%Y-%m-%d"),
                        "qty_ordered": max(qty_req, int(rng.integers(1, 5))),
                        "expedite_flag": expedite,
                        "expedite_surcharge_aed": surcharge,
                    }
                )
                order_seq += 1

                cert_prob = (
                    PROBLEM_CERT_MISSING_RATE if sup_id == PROBLEM_CERT_SUPPLIER else NORMAL_CERT_MISSING_RATE
                )
                cert_missing = int(rng.random() < cert_prob)
                damaged = int(rng.random() < DAMAGED_RECEIPT_RATE)
                fix_hrs = float(
                    np.round(rng.uniform(18, 96) if (cert_missing or damaged) else rng.uniform(0.5, 4.0), 1)
                )
                rel_dt = min(as_of_ts, actual_dt + pd.Timedelta(hours=fix_hrs))

                if damaged and rng.random() < 0.25:
                    disp = "SCRAP_RETURNED"
                elif cert_missing or damaged:
                    disp = "REWORK_CERT_OBTAINED"
                else:
                    disp = "RELEASED_OK"

                receipt_rows.append(
                    {
                        "receipt_id": f"RCP-{receipt_seq:07d}",
                        "order_id": order_id,
                        "part_id": pid,
                        "supplier_id": sup_id,
                        "received_dt": actual_dt.strftime("%Y-%m-%d"),
                        "qty_received": max(1, qty_req),
                        "damaged_flag": damaged,
                        "certificate_missing_flag": cert_missing,
                        "release_dt": rel_dt.strftime("%Y-%m-%d"),
                        "fix_hours": fix_hrs,
                        "ncr_disposition": disp,
                    }
                )
                receipt_seq += 1

    # Generate rotable exchange_loop records with slow return lane
    n_exchanges = 3600
    for _ in range(n_exchanges):
        pid = str(rng.choice(rotable_ids))
        p_info = part_lookup[pid]
        tail_id = str(rng.choice(tail_ids))
        lane = str(rng.choice(lanes, p=lane_probs))
        is_slow_lane = lane in SLOW_RETURN_LANE_ROUTES

        rem_dt = start_ts + pd.Timedelta(days=int(rng.integers(0, SIMULATION_DAYS - 10)))
        core_due_dt = rem_dt + pd.Timedelta(days=21)

        ship_lag = int(rng.integers(14, 38)) if is_slow_lane else int(rng.integers(2, 10))
        ret_ship_dt = rem_dt + pd.Timedelta(days=ship_lag)

        repair_lag = int(p_info["std_repair_tat_days"] * (1.35 if is_slow_lane else 1.0))
        rep_recv_dt = ret_ship_dt + pd.Timedelta(days=int(rng.integers(2, 7)))
        serv_dt = rep_recv_dt + pd.Timedelta(days=max(3, repair_lag))

        is_open = bool(serv_dt > as_of_ts or rng.random() < 0.22)
        if is_open:
            serv_str = ""
            if ret_ship_dt > as_of_ts:
                ret_ship_str = ""
                rep_recv_str = ""
                stage = "REMOVED_PENDING_SHIP"
                cond = "UNSERVICEABLE"
            elif rep_recv_dt > as_of_ts:
                ret_ship_str = ret_ship_dt.strftime("%Y-%m-%d")
                rep_recv_str = ""
                stage = "IN_TRANSIT_RETURN"
                cond = "UNSERVICEABLE"
            else:
                ret_ship_str = ret_ship_dt.strftime("%Y-%m-%d")
                rep_recv_str = rep_recv_dt.strftime("%Y-%m-%d")
                stage = "AT_REPAIR_SHOP"
                cond = "IN_REPAIR"
        else:
            ret_ship_str = ret_ship_dt.strftime("%Y-%m-%d")
            rep_recv_str = rep_recv_dt.strftime("%Y-%m-%d")
            serv_str = serv_dt.strftime("%Y-%m-%d")
            stage = "SERVICEABLE_READY"
            cond = "SERVICEABLE"

        exchange_rows.append(
            {
                "exchange_id": f"EXG-{exch_seq:07d}",
                "serial_no": f"SN-{100000 + exch_seq}",
                "part_id": pid,
                "tail_id": tail_id,
                "return_lane": lane,
                "removal_dt": rem_dt.strftime("%Y-%m-%d"),
                "core_due_dt": core_due_dt.strftime("%Y-%m-%d"),
                "return_ship_dt": ret_ship_str,
                "repair_received_dt": rep_recv_str,
                "serviceable_dt": serv_str,
                "current_stage": stage,
                "condition_code": cond,
                "is_open": is_open,
            }
        )
        exch_seq += 1

    return (
        pd.DataFrame(demand_rows),
        pd.DataFrame(order_rows),
        pd.DataFrame(receipt_rows),
        pd.DataFrame(exchange_rows),
    )


def _generate_stock_snapshots(
    rng: np.random.Generator,
    parts_df: pd.DataFrame,
    n_days: int = SIMULATION_DAYS,
) -> pd.DataFrame:
    start_ts = pd.Timestamp(START_DATE)
    weekly_dates = pd.date_range(start_ts, periods=n_days, freq="D")[::7]
    stores = ["AUH_MAIN_STORE", "AUH_LINE_HOLD"]
    rows = []

    for _, part in parts_df.iterrows():
        c_min = int(part["contract_min_qty"])
        c_max = int(part["contract_max_qty"])
        base_qty = int(rng.integers(max(0, c_min - 2), c_max + 4))

        for snap_dt in weekly_dates:
            delta = int(rng.integers(-2, 3))
            phys_qty = max(0, base_qty + delta)
            quar_qty = int(rng.integers(0, max(1, phys_qty // 5 + 1))) if rng.random() < 0.12 else 0

            if rng.random() < STOCK_MISMATCH_RATE:
                mismatch_shift = int(rng.choice([-4, -2, -1, 1, 2, 4]))
                sys_qty = max(0, phys_qty + mismatch_shift)
            else:
                sys_qty = phys_qty

            rows.append(
                {
                    "snapshot_dt": snap_dt.strftime("%Y-%m-%d"),
                    "part_id": part["part_id"],
                    "store_location": str(rng.choice(stores)),
                    "system_qty": sys_qty,
                    "physical_qty": phys_qty,
                    "quarantined_qty": quar_qty,
                    "contract_min_qty": c_min,
                    "contract_max_qty": c_max,
                }
            )
            base_qty = phys_qty

    return pd.DataFrame(rows)


def generate_all_datasets(output_dir: Path = DATA_RAW_DIR, seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    fleet_df = _generate_fleet(rng)
    parts_df = _generate_part_master(rng)
    sched_df = _generate_maintenance_schedule(rng, fleet_df)
    demand_df, orders_df, receipts_df, exchange_df = _generate_demand_orders_receiving_exchange(
        rng, fleet_df, parts_df, sched_df
    )
    stock_df = _generate_stock_snapshots(rng, parts_df)

    datasets = {
        "fleet": fleet_df,
        "maintenance_schedule": sched_df,
        "part_master": parts_df,
        "demand": demand_df,
        "exchange_loop": exchange_df,
        "stock_snapshots": stock_df,
        "receiving_log": receipts_df,
        "orders": orders_df,
    }

    for name, df in datasets.items():
        df.to_csv(output_dir / f"{name}.csv", index=False)

    return datasets


if __name__ == "__main__":
    generated = generate_all_datasets()
    for name, df in generated.items():
        print(f"{name}.csv -> {len(df):,} rows")