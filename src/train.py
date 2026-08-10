"""Train and compare churn classifiers, then persist the best one."""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config, data, features


def load_tuned_params() -> dict[str, dict]:
    """Read tuned hyperparameters from src/tune.py, if that search has been run."""
    path = config.MODELS_DIR / "best_params.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_models(scale_pos_weight: float) -> dict[str, object]:
    """Four models spanning the interpretability/accuracy trade-off.

    Every one of them handles the ~73/27 class imbalance explicitly, either with
    class weights or with `scale_pos_weight`. Left unhandled, all four collapse
    toward predicting "no churn" and score well on accuracy while being useless.

    Defaults below are sensible starting points; `src/tune.py` overrides them with
    searched values once it has run.
    """
    tuned = load_tuned_params()

    models = {
        "logistic_regression": LogisticRegression(
            solver="saga",
            max_iter=5000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            **tuned.get("logistic_regression", {}),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            **{
                "n_estimators": 500,
                "learning_rate": 0.03,
                "max_depth": 4,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 1.5,
                **tuned.get("xgboost", {}),
            },
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
        "lightgbm": LGBMClassifier(
            **{
                "n_estimators": 600,
                "learning_rate": 0.03,
                "num_leaves": 24,
                "min_child_samples": 30,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 1.5,
                **tuned.get("lightgbm", {}),
            },
            subsample_freq=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
            verbose=-1,
        ),
    }
    return models


def evaluate_holdout(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Score a fitted pipeline on the held-out test set."""
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred)),
    }


def main() -> pd.DataFrame:
    df = features.engineer(data.load_clean())
    X_train, X_test, y_train, y_test = data.split(df)

    print(f"train: {X_train.shape}   test: {X_test.shape}")
    print(f"churn rate — train {y_train.mean():.3%}, test {y_test.mean():.3%}\n")

    preprocessor = features.build_preprocessor(X_train)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )

    rows = []
    fitted: dict[str, Pipeline] = {}

    for name, estimator in build_models(scale_pos_weight).items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])

        started = time.perf_counter()
        # ROC-AUC is threshold-free, so model selection is not contaminated by an
        # arbitrary 0.5 cutoff. The operating threshold is chosen later, on cost.
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - started

        row = {
            "model": name,
            "cv_roc_auc_mean": float(cv_scores.mean()),
            "cv_roc_auc_std": float(cv_scores.std()),
            **evaluate_holdout(pipe, X_test, y_test),
            "fit_seconds": round(elapsed, 2),
        }
        rows.append(row)
        fitted[name] = pipe

        print(
            f"{name:<20} CV AUC {row['cv_roc_auc_mean']:.4f} (+/-{row['cv_roc_auc_std']:.4f})"
            f"   test AUC {row['roc_auc']:.4f}   PR-AUC {row['pr_auc']:.4f}"
            f"   recall {row['recall']:.3f}   [{elapsed:.1f}s]"
        )

    results = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False)
    results.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    best_name = str(results.iloc[0]["model"])
    best_pipe = fitted[best_name]

    joblib.dump(best_pipe, config.MODELS_DIR / "churn_model.pkl")
    for name, pipe in fitted.items():
        joblib.dump(pipe, config.MODELS_DIR / f"pipeline_{name}.pkl")

    # Persist the exact split so evaluate.py scores the same rows train.py did.
    np.save(config.DATA_PROCESSED / "test_index.npy", X_test.index.to_numpy())

    metadata = {
        "best_model": best_name,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features_raw": int(X_train.shape[1]),
        "churn_rate_train": float(y_train.mean()),
        "results": results.to_dict(orient="records"),
    }
    (config.REPORTS_DIR / "training_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"\nBest model: {best_name}  ->  models/churn_model.pkl")
    return results


if __name__ == "__main__":
    main()
