"""
evaluate.py — metrics, SHAP explainability, and diagnostic plots.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless; no display needed on server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    y_pred = model.predict(X_test)
    return {
        "r2":   round(float(r2_score(y_test, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 3),
        "mae":  round(float(mean_absolute_error(y_test, y_pred)), 3),
        "mape": round(float(np.mean(np.abs((y_test - y_pred) / y_test.clip(lower=1))) * 100), 2),
    }


# ── Feature importance ────────────────────────────────────────────────────────

def log_feature_importance(pipe: Pipeline, model_type: str, mlflow_run) -> None:
    """Log a feature importance bar chart to the MLflow run."""
    import mlflow

    model = pipe["model"]
    prep  = pipe["prep"]

    try:
        feat_names = list(prep.get_feature_names_out())
    except Exception:
        feat_names = [f"f{i}" for i in range(model.n_features_in_)]

    if model_type == "xgboost":
        scores = model.feature_importances_
    else:
        scores = model.feature_importances_

    idx = np.argsort(scores)[::-1][:15]   # top 15

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([feat_names[i] for i in idx[::-1]], scores[idx[::-1]], color="#378ADD")
    ax.set_xlabel("Importance (gain)")
    ax.set_title(f"{model_type} feature importance")
    plt.tight_layout()

    path = Path("feature_importance.png")
    fig.savefig(path, dpi=120)
    mlflow.log_artifact(str(path))
    path.unlink()
    plt.close(fig)


# ── SHAP explainability ───────────────────────────────────────────────────────

def compute_shap(
    pipe: Pipeline,
    X_sample: pd.DataFrame,
    model_type: str,
    out_dir: Path = Path("."),
    max_display: int = 15,
) -> shap.Explanation:
    """
    Compute SHAP values on a sample and save summary + beeswarm plots.

    Args:
        pipe:       fitted sklearn Pipeline (prep + model)
        X_sample:   raw feature DataFrame (pre-transform) — keep ≤500 rows for speed
        model_type: "xgboost" or "lightgbm"
        out_dir:    directory to write PNGs
        max_display: number of features to show in the summary plot

    Returns:
        shap.Explanation object (values, base_values, data)
    """
    # Transform features through the prep step
    X_transformed = pipe["prep"].transform(X_sample)

    try:
        feat_names = list(pipe["prep"].get_feature_names_out())
    except Exception:
        feat_names = [f"f{i}" for i in range(X_transformed.shape[1])]

    explainer = shap.TreeExplainer(pipe["model"])
    shap_values = explainer(X_transformed, check_additivity=False)

    # Attach feature names for plots
    shap_values.feature_names = feat_names

    # Summary (dot) plot
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    plt.tight_layout()
    fig.savefig(out_dir / "shap_beeswarm.png", dpi=120)
    plt.close(fig)

    # Bar summary
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.plots.bar(shap_values, max_display=max_display, show=False)
    plt.tight_layout()
    fig.savefig(out_dir / "shap_bar.png", dpi=120)
    plt.close(fig)

    print(f"SHAP plots saved to {out_dir}")
    return shap_values


# ── Predicted vs actual plot ──────────────────────────────────────────────────

def plot_pred_actual(
    pipe: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    out_path: Path = Path("pred_vs_actual.png"),
) -> None:
    y_pred = pipe.predict(X_test)
    lims = (0, max(y_test.max(), y_pred.max()) * 1.05)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, y_pred, alpha=0.35, s=10, color="#378ADD")
    ax.plot(lims, lims, "r--", linewidth=1, alpha=0.6)
    ax.set_xlim(*lims); ax.set_ylim(*lims)
    ax.set_xlabel("Actual EUI (kBtu/ft²/yr)")
    ax.set_ylabel("Predicted EUI")
    ax.set_title("Predicted vs actual — test set")
    r2 = r2_score(y_test, y_pred)
    ax.text(0.05, 0.92, f"R² = {r2:.3f}", transform=ax.transAxes, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    # Quick sanity check — generate dummy data
    from sklearn.datasets import make_regression
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split

    X, y = make_regression(n_samples=500, n_features=8, noise=0.2, random_state=42)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    y = pd.Series(y, name="target")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2)
    model = GradientBoostingRegressor().fit(X_tr, y_tr)

    class _FakePipe:
        def predict(self, X): return model.predict(X)

    metrics = compute_metrics(_FakePipe(), X_te, y_te)
    print("Metrics:", metrics)
