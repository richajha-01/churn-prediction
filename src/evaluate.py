"""Evaluate the saved churn model: plots, threshold selection, explainability."""
from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from . import config, data, features  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

ACCENT = "#2563eb"
WARN = "#dc2626"


def load_artifacts():
    """Reload the saved model and rebuild the identical test split."""
    pipe = joblib.load(config.MODELS_DIR / "churn_model.pkl")
    df = features.engineer(data.load_clean())
    X_train, X_test, y_train, y_test = data.split(df)
    return pipe, X_train, X_test, y_train, y_test


def cost_optimal_threshold(y_true, proba) -> tuple[float, pd.DataFrame]:
    """Pick the probability cutoff that minimises expected business cost.

    The default 0.5 cutoff silently assumes a false negative and a false positive
    hurt equally. In retention they do not: missing a churner costs the customer's
    remaining value (~$500), while a needless retention offer costs ~$50. That
    10:1 ratio pushes the optimal threshold well below 0.5.
    """
    grid = np.linspace(0.05, 0.95, 181)
    rows = []
    for t in grid:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        cost = fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE
        rows.append(
            {
                "threshold": float(t),
                "cost": float(cost),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
                "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            }
        )
    sweep = pd.DataFrame(rows)
    best = float(sweep.loc[sweep["cost"].idxmin(), "threshold"])
    return best, sweep


def plot_roc_pr(y_test, proba) -> None:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    precision, recall, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    baseline = float(np.mean(y_test))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    axes[0].plot(fpr, tpr, color=ACCENT, lw=2, label=f"ROC (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1, label="Random")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    axes[0].legend(loc="lower right", frameon=False)

    axes[1].plot(recall, precision, color=ACCENT, lw=2, label=f"PR (AP = {ap:.3f})")
    axes[1].axhline(baseline, ls="--", color="#94a3b8", lw=1, label=f"Base rate = {baseline:.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve")
    axes[1].legend(loc="upper right", frameon=False)

    fig.savefig(config.FIGURES_DIR / "roc_pr_curves.png")
    plt.close(fig)


def plot_threshold_sweep(sweep: pd.DataFrame, best: float) -> None:
    fig, ax1 = plt.subplots(figsize=(7.5, 4.4))

    ax1.plot(sweep["threshold"], sweep["cost"], color=WARN, lw=2, label="Expected cost")
    ax1.axvline(best, ls="--", color="#0f172a", lw=1.2, label=f"Optimal = {best:.2f}")
    ax1.axvline(0.5, ls=":", color="#94a3b8", lw=1.2, label="Default = 0.50")
    ax1.set(xlabel="Decision threshold", ylabel="Expected cost ($)")
    ax1.set_title("Cost-optimal threshold (FN = $500, FP = $50)")

    ax2 = ax1.twinx()
    ax2.plot(sweep["threshold"], sweep["recall"], color=ACCENT, lw=1.5, alpha=0.8, label="Recall")
    ax2.plot(
        sweep["threshold"], sweep["precision"], color="#16a34a", lw=1.5, alpha=0.8, label="Precision"
    )
    ax2.set_ylabel("Recall / Precision")
    ax2.grid(False)

    handles = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    # Sit the legend under the axes: every corner of this plot has a line in it.
    ax1.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        frameon=False,
        ncols=5,
        fontsize=8,
    )

    fig.savefig(config.FIGURES_DIR / "threshold_sweep.png")
    plt.close(fig)


def plot_confusion(y_test, proba, threshold: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, t, title in (
        (axes[0], 0.5, "Default threshold (0.50)"),
        (axes[1], threshold, f"Cost-optimal threshold ({threshold:.2f})"),
    ):
        cm = confusion_matrix(y_test, (proba >= t).astype(int), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Churned"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        ax.set_title(title)
        ax.grid(False)
    fig.savefig(config.FIGURES_DIR / "confusion_matrices.png")
    plt.close(fig)


def plot_importance(pipe, X_train: pd.DataFrame, top_n: int = 20) -> pd.DataFrame | None:
    """Native model importances, saved as both a figure and a CSV."""
    model = pipe.named_steps["model"]
    names = features.feature_names(pipe.named_steps["prep"])

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        label = "Importance (gain)"
    elif hasattr(model, "coef_"):
        values = np.abs(np.ravel(model.coef_))
        label = "|Coefficient|"
    else:
        return None

    imp = (
        pd.DataFrame({"feature": names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp.to_csv(config.REPORTS_DIR / "feature_importance.csv", index=False)

    head = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(head) + 1.2))
    ax.barh(head["feature"], head["importance"], color=ACCENT)
    ax.set(xlabel=label, title=f"Top {top_n} features — {type(model).__name__}")
    fig.savefig(config.FIGURES_DIR / "feature_importance.png")
    plt.close(fig)
    return imp


def _shap_values(model, matrix: pd.DataFrame, background: pd.DataFrame):
    """Compute SHAP values, picking the fastest explainer the model supports.

    TreeExplainer is exact and fast, but shap 0.49 cannot parse the `base_score`
    format xgboost 3.x writes ("[5E-1]"), so it raises on an otherwise valid model.
    Rather than swap the deployed model for an explainable one, fall back to the
    model-agnostic permutation explainer — slower, but it explains the model that
    actually ships.
    """
    import shap

    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(matrix)
        if isinstance(values, list):  # older API: one array per class
            values = values[1]
        if getattr(values, "ndim", 2) == 3:  # newer API: (rows, features, classes)
            values = values[:, :, 1]
        return values, "exact TreeExplainer"
    except Exception as exc:  # noqa: BLE001
        print(f"  TreeExplainer unavailable ({type(exc).__name__}), using permutation fallback")

    def positive_proba(data):
        return model.predict_proba(data)[:, 1]

    explainer = shap.PermutationExplainer(positive_proba, background)
    return explainer(matrix).values, "PermutationExplainer"


def plot_shap(pipe, X_train: pd.DataFrame, sample: int = 300, background: int = 100) -> bool:
    """SHAP summary plot for the deployed model. Skipped cleanly if shap is absent."""
    try:
        import shap  # noqa: F401
    except ImportError:
        print("  shap not installed, skipping SHAP plot (pip install shap)")
        return False

    model = pipe.named_steps["model"]
    prep = pipe.named_steps["prep"]
    names = features.feature_names(prep)

    sample_df = X_train.sample(min(sample, len(X_train)), random_state=config.RANDOM_STATE)
    matrix = pd.DataFrame(prep.transform(sample_df), columns=names, index=sample_df.index)
    background_df = matrix.sample(
        min(background, len(matrix)), random_state=config.RANDOM_STATE
    )

    try:
        values, method = _shap_values(model, matrix, background_df)
    except Exception as exc:  # noqa: BLE001
        print(f"  SHAP failed entirely ({type(exc).__name__}: {exc}), skipping")
        return False

    plt.figure()
    shap.summary_plot(values, matrix, max_display=18, show=False)
    plt.title(
        f"SHAP feature impact on churn probability ({method})", fontsize=11
    )
    plt.savefig(config.FIGURES_DIR / "shap_summary.png", bbox_inches="tight", dpi=130)
    plt.close("all")

    mean_abs = (
        pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    mean_abs.to_csv(config.REPORTS_DIR / "shap_importance.csv", index=False)
    print(f"  SHAP via {method}; top driver: {mean_abs.iloc[0]['feature']}")
    return True


def main() -> dict:
    pipe, X_train, X_test, y_train, y_test = load_artifacts()
    proba = pipe.predict_proba(X_test)[:, 1]

    best_threshold, sweep = cost_optimal_threshold(y_test, proba)
    sweep.to_csv(config.REPORTS_DIR / "threshold_sweep.csv", index=False)

    plot_roc_pr(y_test, proba)
    plot_threshold_sweep(sweep, best_threshold)
    plot_confusion(y_test, proba, best_threshold)
    plot_importance(pipe, X_train)
    shap_ok = plot_shap(pipe, X_train)

    default_row = sweep.iloc[(sweep["threshold"] - 0.5).abs().idxmin()]
    best_row = sweep.loc[sweep["cost"].idxmin()]
    savings = float(default_row["cost"] - best_row["cost"])

    report = classification_report(
        y_test, (proba >= best_threshold).astype(int), target_names=["Stayed", "Churned"]
    )
    print(report)
    print(f"ROC-AUC          : {roc_auc_score(y_test, proba):.4f}")
    print(f"PR-AUC           : {average_precision_score(y_test, proba):.4f}")
    print(f"Optimal threshold: {best_threshold:.2f}")
    print(
        f"Cost at 0.50     : ${default_row['cost']:,.0f}  ->  "
        f"${best_row['cost']:,.0f} at {best_threshold:.2f}  (saves ${savings:,.0f})"
    )

    summary = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "optimal_threshold": best_threshold,
        "recall_at_optimal": float(best_row["recall"]),
        "precision_at_optimal": float(best_row["precision"]),
        "recall_at_default": float(default_row["recall"]),
        "precision_at_default": float(default_row["precision"]),
        "cost_at_default": float(default_row["cost"]),
        "cost_at_optimal": float(best_row["cost"]),
        "cost_saved_on_test_set": savings,
        "n_test": int(len(y_test)),
        "shap_generated": shap_ok,
        "classification_report": report,
    }
    (config.REPORTS_DIR / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    main()
