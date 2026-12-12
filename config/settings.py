from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Reproducibility & dataset scale
RANDOM_SEED = 42
SIMULATION_MONTHS = 18
SIMULATION_DAYS = 548  # ~18 months
START_DATE = "2025-05-01"
AS_OF_DATE = "2026-10-31"

NUM_AIRCRAFT = 40
NUM_PARTS = 400
NUM_PART_FAMILIES = 40
NUM_PROBLEM_FAMILIES = 10  # 10 problem part families with long repair times
NUM_SUPPLIERS = 12
PROBLEM_CERT_SUPPLIER = "SUP-04"  # One supplier with frequent missing certificates

# Planted operational patterns & thresholds
STOCK_MISMATCH_RATE = 0.05  # ~5% system vs. physical stock mismatches
PROBLEM_CERT_MISSING_RATE = 0.26  # ~26% missing cert vs. ~2% baseline
NORMAL_CERT_MISSING_RATE = 0.02
DAMAGED_RECEIPT_RATE = 0.03
CHECK_PEAK_MONTHS = {5, 6, 9, 10}  # Maintenance check-season demand peaks
SLOW_RETURN_LANE_ROUTES = {"LANE-EU-SLOW", "LANE-ASIA-SLOW"}

# Ageing buckets (days) for open unserviceable / return items
AGEING_BUCKETS = [
    ("0-15d", 0, 15),
    ("16-30d", 16, 30),
    ("30+d", 31, 10_000),
]

# 4-8 week lookahead horizons (in days)
FORECAST_HORIZONS_DAYS = [28, 42, 56]
DEAD_STOCK_DAYS = 180