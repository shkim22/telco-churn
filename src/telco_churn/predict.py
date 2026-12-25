"""Load a trained model and score customers."""

import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from telco_churn.data import ID, make_features, validate
from telco_churn.policy import Policy


def load_model(path: str | Path) -> Pipeline:
    """Load a model, refusing one saved by a different scikit-learn version.

    joblib files can run code when loaded, so only load models you trained.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        return joblib.load(path)


def score(model: Pipeline, customers: pd.DataFrame, policy: Policy) -> pd.DataFrame:
    """Return churn probability, expected value and contact decision, in input order."""
    validate(customers)
    X = make_features(customers)
    p = model.predict_proba(X)[:, 1]
    value = policy.expected_value(p, X["MonthlyCharges"])
    return pd.DataFrame(
        {
            ID: customers[ID].to_numpy(),
            "churn_probability": p,
            "expected_value": value,
            "contact": value > 0,
        }
    )
