"""Randomised hyperparameter search for the tree ensembles.

The untuned comparison in train.py has logistic regression winning. That is a real
result for this dataset — the churn signal here is close to linear — but it is only
a fair conclusion if the tree models have actually been given a chance. This module
searches their parameter space and writes the winning configurations back out so
train.py can use them.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config, data, features

N_ITER = 60

SEARCH_SPACES = {
    "logistic_regression": {
        "model__C": loguniform(1e-3, 1e2),
        "model__penalty": ["l1", "l2"],
    },
    "xgboost": {
        "model__n_estimators": randint(200, 900),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__min_child_weight": randint(1, 12),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(0.5, 20.0),
        "model__reg_alpha": loguniform(1e-3, 2.0),
        "model__gamma": uniform(0.0, 0.5),
    },
    "lightgbm": {
        "model__n_estimators": randint(200, 900),
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__num_leaves": randint(8, 64),
        "model__min_child_samples": randint(10, 80),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(0.5, 20.0),
        "model__reg_alpha": loguniform(1e-3, 2.0),
    },
}


def base_estimators(scale_pos_weight: float) -> dict[str, object]:
    return {
        # saga is the only solver that takes both l1 and l2, so the penalty itself
        # can be part of the search rather than a fixed choice.
        "logistic_regression": LogisticRegression(
            solver="saga",
            max_iter=5000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=config.RANDOM_STATE,
        ),
        "lightgbm": LGBMClassifier(
            class_weight="balanced",
            n_jobs=1,
            random_state=config.RANDOM_STATE,
            verbose=-1,
            subsample_freq=1,
        ),
    }


def main() -> dict:
    df = features.engineer(data.load_clean())
    X_train, _X_test, y_train, _y_test = data.split(df)

    preprocessor = features.build_preprocessor(X_train)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )

    best_params: dict[str, dict] = {}

    for name, estimator in base_estimators(scale_pos_weight).items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        search = RandomizedSearchCV(
            pipe,
            param_distributions=SEARCH_SPACES[name],
            n_iter=N_ITER,
            scoring="roc_auc",
            cv=cv,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            refit=False,
            verbose=0,
        )

        started = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - started

        # Strip the "model__" prefix so the params drop straight into a constructor.
        cleaned = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        cleaned = {
            k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating, float)) else v)
            for k, v in cleaned.items()
        }
        for int_key in ("n_estimators", "max_depth", "num_leaves", "min_child_samples", "min_child_weight"):
            if int_key in cleaned:
                cleaned[int_key] = int(cleaned[int_key])

        best_params[name] = cleaned
        print(
            f"{name:<10} best CV AUC {search.best_score_:.4f}  "
            f"({N_ITER} configs, {elapsed / 60:.1f} min)"
        )
        print(f"           {cleaned}\n")

        results = pd.DataFrame(search.cv_results_)
        results.to_csv(config.REPORTS_DIR / f"tuning_{name}.csv", index=False)

    (config.MODELS_DIR / "best_params.json").write_text(
        json.dumps(best_params, indent=2), encoding="utf-8"
    )
    print(f"Saved tuned parameters -> {config.MODELS_DIR / 'best_params.json'}")
    print("Re-run `python -m src.train` to rebuild the comparison with these settings.")
    return best_params


if __name__ == "__main__":
    main()
