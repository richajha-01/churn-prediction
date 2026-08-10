"""Score new customers with the saved churn model.

    python -m src.predict --demo
    python -m src.predict --csv path/to/customers.csv --out scored.csv
"""
from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from . import config, data, features

DEFAULT_THRESHOLD = 0.5


def load_model():
    path = config.MODELS_DIR / "churn_model.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.train` first.")
    return joblib.load(path)


def operating_threshold() -> float:
    """Use the cost-optimal cutoff from evaluate.py when it is available."""
    path = config.REPORTS_DIR / "evaluation_summary.json"
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["optimal_threshold"])
    return DEFAULT_THRESHOLD


def risk_band(probability: float, threshold: float) -> str:
    """Turn a probability into something a retention team can act on."""
    if probability >= max(threshold * 2, 0.6):
        return "HIGH"
    if probability >= threshold:
        return "MEDIUM"
    return "LOW"


def predict(df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Score a frame of raw customer rows (same columns as the source CSV)."""
    model = load_model()
    threshold = operating_threshold() if threshold is None else threshold

    cleaned = data.clean(df) if config.TARGET in df.columns else data.clean(
        df.assign(**{config.TARGET: "No"})
    )
    engineered = features.engineer(cleaned)

    ids = engineered[config.ID_COL] if config.ID_COL in engineered else pd.Series(range(len(df)))
    X = engineered.drop(columns=[c for c in (config.TARGET, config.ID_COL) if c in engineered])

    proba = model.predict_proba(X)[:, 1]
    return pd.DataFrame(
        {
            "customerID": ids.to_numpy(),
            "churn_probability": proba.round(4),
            "will_churn": (proba >= threshold).astype(int),
            "risk_band": [risk_band(p, threshold) for p in proba],
        }
    )


def demo() -> pd.DataFrame:
    """Score a handful of real rows so the script runs with no arguments."""
    raw = data.load_raw().head(8)
    scored = predict(raw)
    threshold = operating_threshold()
    print(f"Scoring at threshold {threshold:.2f} (cost-optimal)\n")
    print(scored.to_string(index=False))
    print("\nActual churn labels:", raw["Churn"].tolist())
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers for churn risk.")
    parser.add_argument("--csv", help="input CSV with raw customer columns")
    parser.add_argument("--out", help="where to write scored output")
    parser.add_argument("--threshold", type=float, help="override the decision threshold")
    parser.add_argument("--demo", action="store_true", help="score 8 sample customers")
    args = parser.parse_args()

    if args.demo or not args.csv:
        demo()
        return

    scored = predict(pd.read_csv(args.csv), threshold=args.threshold)
    if args.out:
        scored.to_csv(args.out, index=False)
        print(f"Wrote {len(scored)} rows -> {args.out}")
    else:
        print(scored.to_string(index=False))


if __name__ == "__main__":
    main()
