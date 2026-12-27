import hashlib

import numpy as np
import pandas as pd
import pytest

from telco_churn.data import CATEGORIES
from telco_churn.tracking import save_bundle
from telco_churn.train import train


@pytest.fixture
def customers() -> pd.DataFrame:
    """Synthetic customers, so tests need no network. Month-to-month customers churn more."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({c: rng.choice(sorted(v), n) for c, v in CATEGORIES.items()})
    df.insert(0, "customerID", [f"C{i:04d}" for i in range(n)])
    df["tenure"] = rng.integers(0, 73, n)
    df["MonthlyCharges"] = rng.uniform(18, 119, n).round(2)
    p = np.where(df["Contract"] == "Month-to-month", 0.8, 0.1)
    df["Churn"] = np.where(rng.random(n) < p, "Yes", "No")
    return df


@pytest.fixture
def config(customers, tmp_path):
    raw = tmp_path / "raw.csv"
    customers.to_csv(raw, index=False)
    return {
        "data": {
            "url": "unused",
            "raw_path": str(raw),
            "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        },
        "split": {"test_size": 0.25, "seed": 0},
        "model": {"n_knots": 5, "alpha": 1.0, "max_iter": 5000},
        "quality_gate": {"min_roc_auc": 0.6},
    }


@pytest.fixture
def model_dir(config, tmp_path):
    """A trained model exported for serving, without going through MLflow."""
    result = train(config)
    metadata = {
        "model_version": "1-abcdef12",
        "run_id": "abcdef12",
        "git_commit": "0123abc",
        "trained_at": "2026-01-01T00:00:00+00:00",
        "metrics": result.metrics,
        "reference": result.reference,
    }
    save_bundle(result.model, metadata, tmp_path / "models")
    return tmp_path / "models"
