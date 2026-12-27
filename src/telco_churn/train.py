"""Fit and evaluate the model. Knows nothing about MLflow."""

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline

from telco_churn import data
from telco_churn.features import build_preprocessor
from telco_churn.monitoring import build_reference


@dataclass(frozen=True)
class TrainResult:
    model: Pipeline
    metrics: dict[str, float]
    X_test: pd.DataFrame
    y_test: pd.Series
    passed_gate: bool
    reference: dict


def build_model(n_knots: int = 5, alpha: float = 1.0, max_iter: int = 5000) -> Pipeline:
    return make_pipeline(
        build_preprocessor(n_knots), LogisticRegression(alpha=alpha, max_iter=max_iter)
    )


def evaluate(model: Pipeline, X, y) -> dict[str, float]:
    p = model.predict_proba(X)[:, 1]
    return {
        "test_roc_auc": float(roc_auc_score(y, p)),
        "test_pr_auc": float(average_precision_score(y, p)),
        "test_log_loss": float(log_loss(y, p)),
        "test_brier": float(brier_score_loss(y, p)),
    }


def cross_validated(model: Pipeline, X, y) -> dict[str, float]:
    """Scores for choosing between runs, so the test set is not used to pick a winner."""
    folds = StratifiedKFold(5, shuffle=True, random_state=7)
    scores = cross_validate(model, X, y, cv=folds, scoring=["roc_auc", "neg_log_loss"])
    return {
        "cv_roc_auc": float(scores["test_roc_auc"].mean()),
        "cv_log_loss": float(-scores["test_neg_log_loss"].mean()),
    }


def train(config: dict) -> TrainResult:
    source = config["data"]
    path = data.fetch_raw(source["url"], source["raw_path"], source["sha256"])
    X, y = data.load_training_data(path)
    X_train, X_test, y_train, y_test = data.split(X, y, **config["split"])

    model = build_model(**config["model"])
    metrics = cross_validated(model, X_train, y_train)
    model.fit(X_train, y_train)
    metrics |= evaluate(model, X_test, y_test)
    passed = metrics["test_roc_auc"] >= config["quality_gate"]["min_roc_auc"]
    reference = build_reference(X_train, model.predict_proba(X_test)[:, 1])
    return TrainResult(model, metrics, X_test, y_test, passed, reference)
