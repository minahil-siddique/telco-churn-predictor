"""Loading, cleaning and feature definitions for the Telco churn dataset."""

from pathlib import Path
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

TARGET = "Churn"
ID_COL = "customerID"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices"]
BINARY = ["SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
# Raw columns a user (or a CSV upload) must provide.
INPUT_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"] + CATEGORICAL


def load_raw() -> pd.DataFrame:
    """Read the raw CSV, downloading it once if it is not on disk."""
    if not RAW_PATH.exists():
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, RAW_PATH)
    return pd.read_csv(RAW_PATH)


def clean_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types in the input columns. Safe to run on training data and on new customers."""
    df = df.copy()
    # TotalCharges is text with 11 blank values, all for customers with tenure 0:
    # they have not been billed yet, so 0 is the true value, not a missing one.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["tenure"] = df["tenure"].astype(float)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered features, used inside the model pipeline so the app gets them too."""
    df = df.copy()
    df["NumServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    return df


def load_clean() -> tuple[pd.DataFrame, pd.Series]:
    """Return model inputs X (raw columns, cleaned) and target y (1 = churned)."""
    df = clean_inputs(load_raw())
    y = (df[TARGET] == "Yes").astype(int)
    X = df[INPUT_COLUMNS]
    return X, y
