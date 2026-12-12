from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest

from src.recommendations import generate_action_recommendations
from src.risk_model import build_and_save_risk_outputs, forecast_shortage_risk
from tests.test_kpis import _make_sample_datasets


def test_forecast_shortage_risk_horizons_and_bounds() -> None:
    ds = _make_sample_datasets()
    horizons = [28, 42, 56]
    wl = forecast_shortage_risk(ds, as_of_date="2026-01-01", horizons_days=horizons)

    assert not wl.empty
    assert set(wl["horizon_days"].unique()) == {28, 42, 56}
    assert set(wl["horizon_weeks"].unique()) == {4, 6, 8}

    # Every part appears once per horizon
    n_parts = ds["part_master"]["part_id"].nunique()
    assert len(wl) == n_parts * len(horizons)

    # Shortage probability and expected exposure must be valid and non-negative
    assert (wl["shortage_probability"] >= 0.0).all()
    assert (wl["shortage_probability"] <= 1.0).all()
    assert (wl["expected_exposure_aed"] >= 0.0).all()
    assert set(wl["risk_tier"].unique()).issubset({"HIGH_RISK", "MEDIUM_RISK", "LOW_RISK"})


def test_zero_stock_high_defect_yields_high_shortage_prob() -> None:
    ds = _make_sample_datasets()
    # Set PN-1001 stock to 0 and raise defect rate so shortage probability over 8 weeks is high
    ds["stock_snapshots"].loc[ds["stock_snapshots"]["part_id"] == "PN-1001", "physical_qty"] = 0
    ds["stock_snapshots"].loc[ds["stock_snapshots"]["part_id"] == "PN-1001", "system_qty"] = 0
    ds["part_master"].loc[ds["part_master"]["part_id"] == "PN-1001", "daily_defect_rate"] = 0.15

    wl = forecast_shortage_risk(ds, as_of_date="2026-01-01", horizons_days=[56])
    row = wl[wl["part_id"] == "PN-1001"].iloc[0]

    assert row["shortage_probability"] > 0.80
    assert row["risk_tier"] == "HIGH_RISK"
    assert row["expected_exposure_aed"] > 0.0


def test_save_risk_outputs_and_recommendations(tmp_path: Path) -> None:
    ds = _make_sample_datasets()
    wl = build_and_save_risk_outputs(ds, output_dir=tmp_path, as_of_date="2026-01-01")
    assert (tmp_path / "shortage_watchlist.csv").exists()

    recs = generate_action_recommendations(ds, wl, as_of_date="2026-01-01")
    assert not recs.empty
    for col in ["priority", "action", "where", "owner", "impact_to_quantify"]:
        assert col in recs.columns