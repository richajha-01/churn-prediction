"""Central configuration: paths, columns, and modelling constants."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_CSV = DATA_RAW / "telco_customer_churn.csv"

for _d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "Churn"
ID_COL = "customerID"

# Columns that arrive as text but are really numbers.
NUMERIC_COERCE = ["TotalCharges"]

# "No internet service" / "No phone service" are just a verbose "No" — collapsing
# them stops the encoder from spending a column on information already carried by
# InternetService and PhoneService.
VERBOSE_NO = ["No internet service", "No phone service"]

BASE_NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

# Business assumptions used to turn probabilities into a decision threshold.
# Retention offer costs money; losing a customer costs more. See src/evaluate.py.
COST_FALSE_NEGATIVE = 500.0  # value lost when a churner is missed
COST_FALSE_POSITIVE = 50.0  # cost of a needless retention offer
