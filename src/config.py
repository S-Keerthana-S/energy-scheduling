"""All settings of the project live here (paths, dates, job data, emission factors, ...)."""
from pathlib import Path

# ---------------------------------------------------------------- general
SEED = 42
TIMEZONE = "Europe/Berlin"

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

HOURLY_FILE = PROCESSED_DIR / "hourly.csv"
FORECAST_FILE = PROCESSED_DIR / "forecasts.csv"

# Raw SMARD files (German export format: ";" separator, "1.234,56" numbers, "-" = missing)
PRICE_FILE = "Grosshandelspreise_DE-LU.csv"
GENERATION_FILE = "Realisierte_Erzeugung_DE.csv"
CONSUMPTION_FILE = "Realisierter_Stromverbrauch_DE.csv"

# ---------------------------------------------------------------- columns
# German SMARD column name (text before " [") -> short English name used in the project.
# Columns not listed here (e.g. prices of other bidding zones) are dropped.
COLUMN_NAMES = {
    "Deutschland/Luxemburg": "price",          # EUR/MWh
    "Biomasse": "biomass",
    "Wasserkraft": "hydropower",
    "Wind Offshore": "wind_offshore",
    "Wind Onshore": "wind_onshore",
    "Photovoltaik": "solar",
    "Sonstige Erneuerbare": "other_renewable",
    "Kernenergie": "nuclear",
    "Braunkohle": "lignite",
    "Steinkohle": "hard_coal",
    "Erdgas": "natural_gas",
    "Pumpspeicher": "pumped_storage",
    "Sonstige Konventionelle": "other_conventional",
    "Gesamt (Netzlast)": "consumption",        # MWh
}

# Dropped on purpose: the last German nuclear plants closed on 15.04.2023,
# so the column is zero/missing in validation and test.
DROP_COLUMNS = ["nuclear"]

# ---------------------------------------------------------------- data split (local dates, inclusive)
SPLITS = {
    "train": ("2023-01-01", "2025-12-31"),
    "validation": ("2026-01-01", "2026-03-31"),
    "test": ("2026-04-01", "2026-09-30"),
}

# ---------------------------------------------------------------- download (src/download.py only)
SMARD_API = "https://www.smard.de/app/chart_data"
DOWNLOAD_START = "2022-12-31"            # local date, one day before the train set
DOWNLOAD_END = "2026-10-01"              # local date, one day after the test set
QUARTER_HOUR_PRICES_FROM = "2025-10-01"  # SMARD prices are 15-minute from this date
SMARD_PRICE = (4169, "DE-LU")            # (filter id, region)
SMARD_CONSUMPTION = (410, "DE")
SMARD_GENERATION = {                     # English name -> SMARD filter id (region DE)
    "biomass": 4066, "hydropower": 1226, "wind_offshore": 1225, "wind_onshore": 4067,
    "solar": 4068, "other_renewable": 1228, "nuclear": 1224, "lignite": 1223,
    "hard_coal": 4069, "natural_gas": 4071, "pumped_storage": 4070,
    "other_conventional": 1227,
}

# ---------------------------------------------------------------- forecast
ISSUE_HOUR = 10                 # forecast issued every day D at 10:00 local time
HORIZONS = range(1, 8)          # target days D+1 ... D+7
LGBM_GRID = [                   # small grid, chosen on the validation set
    {"num_leaves": nl, "learning_rate": lr, "num_rounds": nr}
    for nl in (15, 31)
    for lr in (0.05, 0.1)
    for nr in (200, 500)
]

# ---------------------------------------------------------------- CO2 (g CO2-eq per kWh)
# Pumped storage is NOT in this list: it is storage, not generation.
EMISSION_FACTORS = {
    "lignite": 820, "hard_coal": 820, "natural_gas": 490, "other_conventional": 490,
    "biomass": 230, "other_renewable": 230, "solar": 48, "hydropower": 24,
    "wind_offshore": 12, "wind_onshore": 11,
}

# ---------------------------------------------------------------- scheduling
HOURS_PER_WEEK = 168            # planning week: 168 hourly slots from Monday 00:00 local
WINDOW_SCALES = [0.5, 1.0, 1.5]  # sensitivity: job time windows are multiplied by these

# One entry per job type. Times are hours of the day (local).
#   days          weekdays on which a job is released (0 = Monday)
#   duration      hours; a (min, max) tuple means a seeded random integer in that range
#   release_hour  job can start at this hour of its day
#   window_hours  job must be finished within this many hours after release
#   fixed_hour    start hour used by the fixed (non-optimised) schedule
# Windows that would end after the planning week are cut at the end of the week.
JOBS = [
    {"name": "heat_treatment", "machine": "furnace", "duration": 3, "power_kw": 400,
     "days": [0, 1, 2, 3, 4], "release_hour": 6, "window_hours": 48, "fixed_hour": 8},
    {"name": "press_run", "machine": "press", "duration": 2, "power_kw": 250,
     "days": [0, 1, 2, 3, 4], "release_hour": 6, "window_hours": 48, "fixed_hour": 8},
    {"name": "compressed_air_refill", "machine": "compressor", "duration": (1, 2), "power_kw": 90,
     "days": [0, 1, 2, 3, 4, 5, 6], "release_hour": 0, "window_hours": 24, "fixed_hour": 8},
    {"name": "forklift_charging", "machine": "charging_station", "duration": 4, "power_kw": 60,
     "days": [0, 1, 2, 3, 4, 5, 6], "release_hour": 18, "window_hours": 12, "fixed_hour": 22},
]

STRATEGIES = ["fixed", "forecast", "perfect"]

# ---------------------------------------------------------------- figures
DPI = 300
COLORS = {  # one fixed colour per strategy / model, same in every figure
    "fixed": "#257de0", "forecast": "#f47230", "perfect": "#00b894",
    "naive1": "#257de0", "naive7": "#f47230", "lightgbm": "#00b894",
}
