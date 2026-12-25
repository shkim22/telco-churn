"""Fit, evaluate and save the model."""

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline

from telco_churn import data
from telco_churn.features import build_preprocessor


class QualityGateError(RuntimeError):
    """The trained model scored below the minimum allowed."""


def build_model(n_knots: int = 5, alpha: float = 1.0, max_iter: int = 5000) -> Pipeline:
    return make_pipeline(
        build_preprocessor(n_knots), LogisticRegression(alpha=alpha, max_iter=max_iter)
    )


def evaluate(model: Pipeline, X, y) -> dict[str, float]:
    p = model.predict_proba(X)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted": float(p.mean()),
        "churn_rate": float(y.mean()),
    }


def run(config: dict) -> dict:
    """Train from a config, save model.joblib and metadata.json, and return the metadata."""
    source = config["data"]
    path = data.fetch_raw(source["url"], source["raw_path"], source["sha256"])
    X, y = data.load_training_data(path)
    X_train, X_test, y_train, y_test = data.split(X, y, **config["split"])

    model = build_model(**config["model"]).fit(X_train, y_train)
    metrics = evaluate(model, X_test, y_test)

    minimum = config["quality_gate"]["min_roc_auc"]
    if metrics["roc_auc"] < minimum:
        raise QualityGateError(f"ROC AUC {metrics['roc_auc']:.3f} is below {minimum}; not saved")

    metadata = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": {"train": len(X_train), "test": len(X_test)},
        "metrics": metrics,
        "config": config,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
