"""Compare live predictions with training data, and with what customers actually did."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from telco_churn.data import NUMERIC

SCORE = "churn_probability"


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # "ok", "watch", "alert" or "not enough data"
    detail: str
    psi: float | None = None


# --- Reference profile, saved with the model ---------------------------------


def _numeric_profile(values) -> dict:
    values = np.asarray(values, dtype=float)
    edges = np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9)))
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def build_reference(X_train: pd.DataFrame, test_scores) -> dict:
    """Summarise training features and held-out scores as counts, with no customer rows."""
    profile = {SCORE: _numeric_profile(test_scores)}
    for column in X_train:
        if column in NUMERIC:
            profile[column] = _numeric_profile(X_train[column])
        else:
            counts = X_train[column].astype(str).value_counts().sort_index()
            profile[column] = {"categories": counts.index.tolist(), "counts": counts.tolist()}
    return profile


# --- Drift ---------------------------------------------------------------------


def _count_like(reference: dict, values: pd.Series) -> np.ndarray:
    if "edges" in reference:
        bins = np.searchsorted(reference["edges"], values.astype(float), side="right")
        return np.bincount(bins, minlength=len(reference["counts"]))
    return values.astype(str).value_counts().reindex(reference["categories"], fill_value=0).values


def psi(expected_counts, actual_counts) -> float:
    """Population stability index. Half a count is added to each bin to avoid log(0)."""
    expected = np.asarray(expected_counts, dtype=float) + 0.5
    actual = np.asarray(actual_counts, dtype=float) + 0.5
    expected /= expected.sum()
    actual /= actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _biggest_move(reference: dict, counts: np.ndarray) -> str:
    before = np.array(reference["counts"]) / np.sum(reference["counts"])
    after = counts / counts.sum()
    i = int(np.argmax(np.abs(after - before)))
    if "categories" in reference:
        label = reference["categories"][i]
    else:
        edges = reference["edges"]
        if i == 0:
            label = f"below {edges[0]:.3g}"
        elif i == len(edges):
            label = f"{edges[-1]:.3g} and up"
        else:
            label = f"{edges[i - 1]:.3g} to {edges[i]:.3g}"
    return f"{label}: {before[i]:.0%} -> {after[i]:.0%}"


def check_drift(predictions: pd.DataFrame, reference: dict, config: dict) -> list[Check]:
    if len(predictions) < config["min_predictions"]:
        detail = f"{len(predictions)} predictions, need {config['min_predictions']}"
        return [Check("drift", "not enough data", detail)]
    checks = []
    for name, profile in reference.items():
        counts = _count_like(profile, predictions[name])
        value = psi(profile["counts"], counts)
        status = "ok"
        if value >= config["psi_alert"]:
            status = "alert"
        elif value >= config["psi_watch"]:
            status = "watch"
        checks.append(Check(name, status, _biggest_move(profile, counts), value))
    return sorted(checks, key=lambda c: -c.psi)


# --- Performance ---------------------------------------------------------------


def expected_auc(p: np.ndarray) -> float:
    """The ROC AUC these scores would give if the predicted probabilities were right.

    AUC depends on who is scored: similar customers are harder to rank. Comparing
    with this, not the training score, separates a new customer mix from a worse model.
    """
    labels = np.repeat([1, 0], len(p))
    return float(roc_auc_score(labels, np.tile(p, 2), sample_weight=np.concatenate([p, 1 - p])))


def check_performance(
    predictions: pd.DataFrame, outcomes: pd.DataFrame, config: dict
) -> list[Check]:
    """Compare predictions with outcomes. Alert only on gaps too large to be chance."""
    known = predictions.merge(outcomes, on="prediction_id", validate="one_to_one")
    unexpected = set(known["churned"]) - {"Yes", "No"}
    if unexpected:
        raise ValueError(f"churned must be Yes or No, found {sorted(map(str, unexpected))}")
    y = (known["churned"] == "Yes").to_numpy()
    p = known[SCORE].to_numpy(dtype=float)
    if min(y.sum(), (~y).sum()) < config["min_churners"]:
        detail = f"{y.sum()} churners in {len(y)} outcomes, need {config['min_churners']}"
        return [Check("performance", "not enough data", detail)]

    auc, expected = roc_auc_score(y, p), expected_auc(p)
    rng = np.random.default_rng(0)
    samples = (rng.integers(0, len(y), len(y)) for _ in range(500))
    low, high = np.percentile([roc_auc_score(y[s], p[s]) for s in samples], [2.5, 97.5])
    dropped = expected - auc > config["max_auc_drop"] and high < expected

    gap = p.mean() - y.mean()
    noise = 2 * np.sqrt(np.sum(p * (1 - p))) / len(p)
    miscalibrated = abs(gap) > max(config["max_calibration_gap"], noise)
    return [
        Check(
            "ROC AUC",
            "alert" if dropped else "ok",
            f"{auc:.3f} (95% CI {low:.3f} to {high:.3f}), {expected:.3f} expected on this mix",
        ),
        Check(
            "calibration",
            "alert" if miscalibrated else "ok",
            f"predicted {p.mean():.1%} churn, actual {y.mean():.1%}, {len(y)} outcomes",
        ),
    ]


# --- Loading -------------------------------------------------------------------


def load_predictions(
    path: str | Path, model_version: str, days: float | None = None
) -> pd.DataFrame:
    """Read this model's logged predictions, with features as columns."""
    since = datetime.now(UTC) - timedelta(days=days) if days else None
    rows = []
    with Path(path).open() as file:
        for line in file:
            record = json.loads(line)
            if record["model_version"] != model_version:
                continue
            if since and datetime.fromisoformat(record["at"]) < since:
                continue
            rows.append(record | record.pop("features"))
    return pd.DataFrame(rows)
