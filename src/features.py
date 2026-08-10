"""Feature engineering and the sklearn preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Add-ons that exist mainly to make the contract sticky. Customers who buy none of
# them have nothing tying them to the provider.
STICKY_ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the features that encode churn intuition the raw columns miss."""
    df = df.copy()

    # How many paid services the customer actually holds. A single-service
    # customer is far easier to lose than a bundled one.
    df["num_services"] = sum(
        (df[col] != "No").astype(int) for col in SERVICE_COLS if col in df
    )

    df["num_sticky_addons"] = sum(
        (df[col] == "Yes").astype(int) for col in STICKY_ADDONS if col in df
    )
    df["has_no_addons"] = (df["num_sticky_addons"] == 0).astype(int)

    # Average spend per month of tenure. Diverging from MonthlyCharges means the
    # customer's plan has changed — an upsell, or a downgrade before leaving.
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )
    df["spend_trend"] = df["MonthlyCharges"] - df["avg_monthly_spend"]

    # Price per service: a customer paying a lot for very little is a flight risk.
    df["charge_per_service"] = df["MonthlyCharges"] / df["num_services"].clip(lower=1)

    # Tenure bands capture the sharp non-linearity in the first year, where most
    # churn happens.
    df["tenure_band"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, np.inf],
        labels=["0-6m", "6-12m", "1-2y", "2-4y", "4y+"],
    ).astype(str)

    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

    # The two highest-signal risk flags in this dataset, combined.
    df["month_to_month_and_new"] = (
        (df["Contract"] == "Month-to-month") & (df["tenure"] <= 12)
    ).astype(int)

    df["electronic_check"] = (df["PaymentMethod"] == "Electronic check").astype(int)

    return df


def split_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) for the given frame."""
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """One-hot encode categoricals and standardise numerics.

    Scaling is only needed by logistic regression, but keeping one shared
    preprocessor means every model sees an identical feature matrix, so the
    comparison between them is honest.
    """
    numeric, categorical = split_column_types(X)

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scale", StandardScaler())]), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Readable output feature names, for plots and SHAP."""
    return [str(name) for name in preprocessor.get_feature_names_out()]
