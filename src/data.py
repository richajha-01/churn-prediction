"""Load and clean the Telco customer churn dataset."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw() -> pd.DataFrame:
    """Read the raw CSV exactly as distributed, with no cleaning applied."""
    if not config.RAW_CSV.exists():
        raise FileNotFoundError(
            f"{config.RAW_CSV} not found. Run `python -m src.data --download` first."
        )
    return pd.read_csv(config.RAW_CSV)


def download_raw() -> None:
    """Fetch the dataset from its public mirror into data/raw/."""
    import urllib.request

    url = (
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
        "master/data/Telco-Customer-Churn.csv"
    )
    config.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        config.RAW_CSV.write_bytes(resp.read())
    print(f"Saved {config.RAW_CSV} ({config.RAW_CSV.stat().st_size / 1e6:.2f} MB)")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the fixes the raw file needs before any modelling can happen.

    Three real problems live in this file:
      1. `TotalCharges` is stored as text and holds a blank string for the 11
         customers whose tenure is 0 — they have not been billed yet.
      2. Several service columns encode "No" three different ways.
      3. `SeniorCitizen` is an int flag while every other binary is Yes/No.
    """
    df = df.copy()

    for col in config.NUMERIC_COERCE:
        df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")

    # tenure == 0 means the customer has not been billed yet, so 0 is the honest
    # value here — not a missing one to impute.
    new_customers = df["tenure"] == 0
    df.loc[new_customers & df["TotalCharges"].isna(), "TotalCharges"] = 0.0

    df = df.replace(config.VERBOSE_NO, "No")

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    df[config.TARGET] = (df[config.TARGET] == "Yes").astype(int)

    return df


def load_clean() -> pd.DataFrame:
    """Convenience wrapper: read the raw file and clean it."""
    return clean(load_raw())


def split(df: pd.DataFrame):
    """Stratified train/test split that drops the ID column.

    Stratifying matters here: churn runs at roughly 27%, so an unstratified split
    can shift the positive rate enough to make fold scores incomparable.
    """
    y = df[config.TARGET]
    X = df.drop(columns=[config.TARGET, config.ID_COL])
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )


if __name__ == "__main__":
    import sys

    if "--download" in sys.argv:
        download_raw()

    frame = load_clean()
    print(f"shape: {frame.shape}")
    print(f"churn rate: {frame[config.TARGET].mean():.3%}")
    print(f"missing values remaining: {int(frame.isna().sum().sum())}")
