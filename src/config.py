"""
config.py — central paths and constants for the pipeline.
All other modules import from here; change paths once, propagates everywhere.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "nyc_energy_disclosure.csv"
PROCESSED_PARQUET = DATA_DIR / "buildings_clean.parquet"
MLFLOW_DIR = ROOT / "mlflow_runs"

# ── MLflow ───────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI = f"file://{MLFLOW_DIR}"
EXPERIMENT_NAME = "nyc-energy-eui"

# ── Target & features ────────────────────────────────────────────────────────
TARGET_COL = "site_eui"           # kBtu/ft²/yr — regression target

NUMERIC_FEATURES = [
    "year_built",
    "gross_floor_area",
    "building_age",               # derived: 2024 - year_built
    "number_of_buildings",
]

CATEGORICAL_FEATURES = [
    "property_type",
    "borough",
    "primary_fuel_type",
    "largest_property_use_type",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ── Model defaults ────────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1                    # fraction of train set used as val during HPO

# ── XGBoost defaults (overridden by Optuna best params if available) ──────────
XGB_DEFAULTS = {
    "n_estimators": 400,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# ── Optuna search space ───────────────────────────────────────────────────────
OPTUNA_N_TRIALS = 100
OPTUNA_TIMEOUT = 600              # seconds; whichever comes first
