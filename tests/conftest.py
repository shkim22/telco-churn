import numpy as np
import pandas as pd
import pytest

from telco_churn.data import CATEGORIES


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
