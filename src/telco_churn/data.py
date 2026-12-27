"""Download, validate, clean and split customer data."""

import hashlib
import os
import ssl
import time
import urllib.request
from pathlib import Path

import pandas as pd
import truststore
from sklearn.model_selection import train_test_split

ID = "customerID"
TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges"]

_YES_NO = {"Yes", "No"}
_INTERNET_ADDON = _YES_NO | {"No internet service"}
CATEGORIES = {
    "gender": {"Female", "Male"},
    "SeniorCitizen": {0, 1},
    "Partner": _YES_NO,
    "Dependents": _YES_NO,
    "PhoneService": _YES_NO,
    "MultipleLines": _YES_NO | {"No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": _INTERNET_ADDON,
    "OnlineBackup": _INTERNET_ADDON,
    "DeviceProtection": _INTERNET_ADDON,
    "TechSupport": _INTERNET_ADDON,
    "StreamingTV": _INTERNET_ADDON,
    "StreamingMovies": _INTERNET_ADDON,
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": _YES_NO,
    "PaymentMethod": {
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    },
}


class DataValidationError(ValueError):
    """Input data does not match what the model expects."""


def fetch_raw(url: str, path: str | Path, sha256: str) -> Path:
    """Download the raw file if it is absent, and verify its checksum either way."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(_download(url))
        _check_sha256(tmp, sha256)
        os.replace(tmp, path)
    _check_sha256(path, sha256)
    return path


def _download(url: str, attempts: int = 4) -> bytes:
    """Download a file, retrying network errors and 429 or 5xx responses."""
    # Use the operating system's certificates: python.org's macOS build ships with none.
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60, context=context) as response:
                return response.read()
        except OSError as error:  # includes URLError, HTTPError and timeouts
            status = getattr(error, "code", None)
            permanent = status is not None and status != 429 and status < 500
            if permanent or attempt == attempts:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _check_sha256(path: Path, expected: str) -> None:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise DataValidationError(f"{path} has checksum {actual}, expected {expected}")


def validate(df: pd.DataFrame, require_target: bool = False) -> None:
    """Raise DataValidationError listing every problem found."""
    required = [ID, *NUMERIC, *CATEGORIES] + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")

    problems = []
    if df.empty:
        problems.append("no rows")
    if df[ID].isna().any() or df[ID].duplicated().any():
        problems.append(f"{ID} has missing or duplicate values")
    for col in NUMERIC:
        values = pd.to_numeric(df[col], errors="coerce")
        bad = int((~values.between(0, float("inf"), inclusive="left")).sum())
        if bad:
            problems.append(f"{col}: {bad} missing, non-numeric, infinite or negative values")
    allowed = CATEGORIES | ({TARGET: _YES_NO} if require_target else {})
    for col, values in allowed.items():
        unexpected = df.loc[~df[col].isin(values), col].unique().tolist()
        if unexpected:
            problems.append(f"{col}: unexpected values {unexpected[:5]}")
    if problems:
        raise DataValidationError("; ".join(problems))


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return model inputs. Training and scoring must both go through this.

    TotalCharges is ignored: it is tenure x MonthlyCharges to within rounding.
    """
    X = df[[*NUMERIC, *CATEGORIES]].copy()
    X[NUMERIC] = X[NUMERIC].apply(pd.to_numeric).astype(float)
    return X.replace({"No internet service": "No", "No phone service": "No"})


def make_target(df: pd.DataFrame) -> pd.Series:
    return (df[TARGET] == "Yes").astype(int)


def load_training_data(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    validate(df, require_target=True)
    return make_features(df), make_target(df)


def split(X: pd.DataFrame, y: pd.Series, test_size: float, seed: int):
    """Return X_train, X_test, y_train, y_test, stratified on churn."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
