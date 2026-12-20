"""Paths and study settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

FIRST_YEAR, LAST_YEAR = 2003, 2024
CLIMATE_START, CLIMATE_END = "2002-01-01", "2024-12-31"

# Disease codes in Thailand's surveillance system: all three are dengue.
DISEASES = {"DF": 66, "DHF": 26, "DSS": 27}

# First month that is ever forecast; everything before it is initial training.
FIRST_TARGET = "2012-01-01"
HORIZONS = (1, 3)
# Quantiles needed for central 50% and 90% prediction intervals.
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
