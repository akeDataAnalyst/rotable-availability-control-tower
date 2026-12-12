from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest

from src.kpis import (
    _filter_datasets,
    build_and_save_kpi_outputs,
    compute_availability_and_pareto,
    compute_exchange_kpis,
    compute_inventory_and_receiving_kpis,
)


def _make_sample_datasets() -> dict[str, pd.DataFrame]:
    fleet = pd.DataFrame(
        [
            {"tail_id": "AC-01", "aircraft_type": "B787-9", "home_station": "AUH", "in_service_date": "2020-01-01"},
            {"tail_id": "AC-02", "aircraft_type": "B777-300ER", "home_station": "AUH", "in_service_date": "2019-06-01"},
        ]
    )
    maintenance_schedule = pd.DataFrame(
        [
            {
                "task_id": "WO-1",
                "tail_id": "AC-01",
                "aircraft_type": "B787-9",
                "check_type": "C_CHECK",
                "planned_start_dt": "2025-10-01",
                "planned_end_dt": "2025-10-05",
                "actual_start_dt": "2025-10-01",
                "status": "COMPLETED",
            },
            {
                "task_id": "WO-2",
                "tail_id": "AC-02",
                "aircraft_type": "B777-300ER",
                "check_type": "LINE",
                "planned_start_dt": "2025-10-05",
                "planned_end_dt": "2025-10-05",
                "actual_start_dt": "2025-10-06",
                "status": "DELAYED_MATERIAL",
            },
        ]
    )
    part_master = pd.DataFrame(
        [
            {
                "part_id": "PN-1001",
                "part_family": "FAM-01_AVIONICS",
                "is_rotable": True,
                "criticality_tier": "AOG_CRITICAL",
                "unit_cost_aed": 100_000.0,
                "contract_min_qty": 2,
                "contract_max_qty": 6,
                "std_repair_tat_days": 45,
                "problem_family_flag": True,
                "daily_defect_rate": 0.02,
            },
            {
                "part_id": "PN-1002",
                "part_family": "FAM-02_HYDRAULICS",
                "is_rotable": False,
                "criticality_tier": "STANDARD",
                "unit_cost_aed": 1_000.0,
                "contract_min_qty": 10,
                "contract_max_qty": 30,
                "std_repair_tat_days": 7,
                "problem_family_flag": False,
                "daily_defect_rate": 0.005,
            },
        ]
    )
    demand = pd.DataFrame(
        [
            {
                "demand_id": "DEM-1",
                "task_id": "WO-1",
                "tail_id": "AC-01",
                "part_id": "PN-1001",
                "demand_type": "PLANNED_CHECK",
                "required_dt": "2025-10-01",
                "issued_dt": "2025-10-01",
                "qty_required": 1,
                "qty_issued": 1,
                "delay_minutes": 0,
                "delay_cause": "NONE",
                "task_status": "COMPLETED",
            },
            {
                "demand_id": "DEM-2",
                "task_id": "WO-2",
                "tail_id": "AC-02",
                "part_id": "PN-1002",
                "demand_type": "AOG_DEFECT",
                "required_dt": "2025-10-05",
                "issued_dt": "2025-10-06",
                "qty_required": 2,
                "qty_issued": 1,
                "delay_minutes": 600,
                "delay_cause": "MISSING_CERT_HOLD",
                "task_status": "DELAYED_MATERIAL",
            },
            {
                "demand_id": "DEM-3",
                "task_id": "WO-2",
                "tail_id": "AC-02",
                "part_id": "PN-1002",
                "demand_type": "UNSCHEDULED_DEFECT",
                "required_dt": "2025-10-05",
                "issued_dt": "2025-10-05",
                "qty_required": 1,
                "qty_issued": 1,
                "delay_minutes": 400,
                "delay_cause": "LATE_CORE_RETURN",
                "task_status": "DELAYED_MATERIAL",
            },
        ]
    )
    exchange_loop = pd.DataFrame(
        [
            {
                "exchange_id": "EXG-1",
                "serial_no": "SN-1",
                "part_id": "PN-1001",
                "tail_id": "AC-01",
                "return_lane": "LANE-EU-SLOW",
                "removal_dt": "2025-12-20",
                "core_due_dt": "2026-01-10",
                "return_ship_dt": "2025-12-25",
                "repair_received_dt": "2025-12-28",
                "serviceable_dt": "",
                "current_stage": "AT_REPAIR_SHOP",
                "condition_code": "IN_REPAIR",
                "is_open": True,
            },
            {
                "exchange_id": "EXG-2",
                "serial_no": "SN-2",
                "part_id": "PN-1001",
                "tail_id": "AC-01",
                "return_lane": "LANE-EU-SLOW",
                "removal_dt": "2025-12-01",
                "core_due_dt": "2025-12-22",
                "return_ship_dt": "2025-12-08",
                "repair_received_dt": "2025-12-12",
                "serviceable_dt": "",
                "current_stage": "AT_REPAIR_SHOP",
                "condition_code": "IN_REPAIR",
                "is_open": True,
            },
            {
                "exchange_id": "EXG-3",
                "serial_no": "SN-3",
                "part_id": "PN-1001",
                "tail_id": "AC-01",
                "return_lane": "LANE-GCC-FAST",
                "removal_dt": "2025-11-01",
                "core_due_dt": "2025-11-22",
                "return_ship_dt": "2025-11-03",
                "repair_received_dt": "2025-11-05",
                "serviceable_dt": "",
                "current_stage": "AT_REPAIR_SHOP",
                "condition_code": "IN_REPAIR",
                "is_open": True,
            },
        ]
    )
    stock_snapshots = pd.DataFrame(
        [
            {
                "snapshot_dt": "2025-12-28",
                "part_id": "PN-1001",
                "store_location": "AUH_MAIN_STORE",
                "system_qty": 4,
                "physical_qty": 4,
                "quarantined_qty": 0,
                "contract_min_qty": 2,
                "contract_max_qty": 6,
            },
            {
                "snapshot_dt": "2025-12-28",
                "part_id": "PN-1002",
                "store_location": "AUH_MAIN_STORE",
                "system_qty": 12,
                "physical_qty": 10,
                "quarantined_qty": 1,
                "contract_min_qty": 10,
                "contract_max_qty": 30,
            },
        ]
    )
    receiving_log = pd.DataFrame(
        [
            {
                "receipt_id": "RCP-1",
                "order_id": "ORD-1",
                "part_id": "PN-1001",
                "supplier_id": "SUP-04",
                "received_dt": "2025-10-10",
                "qty_received": 1,
                "damaged_flag": 0,
                "certificate_missing_flag": 1,
                "release_dt": "2025-10-12",
                "fix_hours": 48.0,
                "ncr_disposition": "REWORK_CERT_OBTAINED",
            },
            {
                "receipt_id": "RCP-2",
                "order_id": "ORD-2",
                "part_id": "PN-1002",
                "supplier_id": "SUP-01",
                "received_dt": "2025-10-11",
                "qty_received": 5,
                "damaged_flag": 0,
                "certificate_missing_flag": 0,
                "release_dt": "2025-10-11",
                "fix_hours": 1.5,
                "ncr_disposition": "RELEASED_OK",
            },
        ]
    )
    orders = pd.DataFrame(
        [
            {
                "order_id": "ORD-1",
                "part_id": "PN-1001",
                "supplier_id": "SUP-04",
                "order_type": "RO_REPAIR",
                "order_dt": "2025-09-20",
                "promised_dt": "2025-10-10",
                "actual_dt": "2025-10-10",
                "qty_ordered": 1,
                "expedite_flag": 1,
                "expedite_surcharge_aed": 8_000.0,
            },
            {
                "order_id": "ORD-2",
                "part_id": "PN-1002",
                "supplier_id": "SUP-01",
                "order_type": "PO_PURCHASE",
                "order_dt": "2025-09-25",
                "promised_dt": "2025-10-11",
                "actual_dt": "2025-10-11",
                "qty_ordered": 5,
                "expedite_flag": 0,
                "expedite_surcharge_aed": 0.0,
            },
        ]
    )
    return {
        "fleet": fleet,
        "maintenance_schedule": maintenance_schedule,
        "part_master": part_master,
        "demand": demand,
        "exchange_loop": exchange_loop,
        "stock_snapshots": stock_snapshots,
        "receiving_log": receiving_log,
        "orders": orders,
    }


def test_fill_rate_aog_mttr_expedite_and_pareto() -> None:
    ds = _make_sample_datasets()
    metrics, pareto_df = compute_availability_and_pareto(ds["demand"], ds["part_master"], ds["orders"])

    # WO-1 supplied on time (1 of 2 tasks); WO-2 delayed
    assert metrics["tasks_started"] == 2
    assert metrics["tasks_fully_supplied"] == 1
    assert metrics["task_fill_rate"] == pytest.approx(0.5)

    # 1 AOG defect with 600 delay minutes -> 10.0 hours MTTR
    assert metrics["aog_events"] == 1
    assert metrics["aog_mttr_hours"] == pytest.approx(10.0)

    # 1 of 2 orders expedited -> 0.50 share, AED 8,000 surcharge
    assert metrics["expedite_share"] == pytest.approx(0.5)
    assert metrics["expedite_surcharge_aed"] == pytest.approx(8_000.0)

    # Pareto: 600 + 400 = 1000 total minutes -> 60% and 40%, cumulative 100%
    assert list(pareto_df["delay_cause"]) == ["MISSING_CERT_HOLD", "LATE_CORE_RETURN"]
    assert pareto_df.loc[0, "share_pct"] == pytest.approx(60.0)
    assert pareto_df.loc[1, "cum_share_pct"] == pytest.approx(100.0)


def test_exchange_ageing_buckets_as_of_date() -> None:
    ds = _make_sample_datasets()
    # as_of_date = 2026-01-01:
    # EXG-1 removed 2025-12-20 -> 12 days -> 0-15d
    # EXG-2 removed 2025-12-01 -> 31 days -> 30+d
    # EXG-3 removed 2025-11-01 -> 61 days -> 30+d
    _, ageing_df = compute_exchange_kpis(ds["exchange_loop"], ds["part_master"], as_of_date="2026-01-01")
    pivot = ageing_df.pivot(index="return_lane", columns="ageing_bucket", values="open_rotables").fillna(0)

    assert pivot.loc["LANE-EU-SLOW", "0-15d"] == 1
    assert pivot.loc["LANE-EU-SLOW", "30+d"] == 1
    assert pivot.loc["LANE-GCC-FAST", "30+d"] == 1


def test_inventory_accuracy_dead_stock_and_receiving_ncr() -> None:
    ds = _make_sample_datasets()
    # as_of_date = 2026-01-01; cutoff 180d is 2025-07-05. Both parts issued in Oct 2025 -> not dead stock.
    inv_metrics, _, rcp_df = compute_inventory_and_receiving_kpis(
        ds["stock_snapshots"],
        ds["demand"],
        ds["part_master"],
        ds["receiving_log"],
        as_of_date="2026-01-01",
    )
    assert inv_metrics["inventory_accuracy"] == pytest.approx(0.5)
    assert inv_metrics["min_max_compliance"] == pytest.approx(1.0)
    assert inv_metrics["dead_stock_value_aed"] == pytest.approx(0.0)

    sup04_row = rcp_df[rcp_df["supplier_id"] == "SUP-04"].iloc[0]
    assert sup04_row["missing_cert_rate"] == pytest.approx(1.0)
    assert sup04_row["avg_fix_hours"] == pytest.approx(48.0)


def test_filter_and_save_kpi_outputs(tmp_path: Path) -> None:
    ds = _make_sample_datasets()
    filtered = _filter_datasets(ds, aircraft_type="B787-9", criticality_tier="AOG_CRITICAL")
    assert set(filtered["demand"]["tail_id"]) == {"AC-01"}

    saved = build_and_save_kpi_outputs(ds, output_dir=tmp_path)
    assert (tmp_path / "kpi_metrics.csv").exists()
    assert (tmp_path / "delay_pareto.csv").exists()
    assert (tmp_path / "exchange_ageing.csv").exists()
    assert (tmp_path / "inventory_audit.csv").exists()
    assert (tmp_path / "receiving_quality.csv").exists()
    assert "kpi_metrics" in saved