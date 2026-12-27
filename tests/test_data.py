import hashlib
import io
import urllib.error

import pytest

from telco_churn import data
from telco_churn.data import DataValidationError, fetch_raw, make_features, validate


def test_valid_data_passes(customers):
    validate(customers, require_target=True)


def test_scoring_data_needs_no_target(customers):
    validate(customers.drop(columns="Churn"))


@pytest.mark.parametrize(
    "column, value",
    [
        ("Contract", "Weekly"),
        ("Contract", None),
        ("tenure", -1),
        ("MonthlyCharges", None),
        ("MonthlyCharges", float("inf")),
        ("customerID", "C0001"),
    ],
)
def test_bad_value_is_rejected(customers, column, value):
    customers[column] = customers[column].astype(object)
    customers.loc[0, column] = value
    with pytest.raises(DataValidationError, match=column):
        validate(customers)


def test_missing_column_is_rejected(customers):
    with pytest.raises(DataValidationError, match="tenure"):
        validate(customers.drop(columns="tenure"))


def test_features_exclude_id_and_target_and_collapse_no_service(customers):
    X = make_features(customers)
    assert not {"customerID", "Churn", "TotalCharges"} & set(X)
    assert set(X["OnlineSecurity"]) == {"Yes", "No"}
    assert set(X["MultipleLines"]) == {"Yes", "No"}


def test_changed_raw_file_is_rejected(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("original")
    digest = hashlib.sha256(b"original").hexdigest()
    assert fetch_raw("unused", raw, digest) == raw
    raw.write_text("edited")
    with pytest.raises(DataValidationError, match="checksum"):
        fetch_raw("unused", raw, digest)


@pytest.mark.parametrize("status, calls", [(503, 2), (404, 1)])
def test_download_retries_only_temporary_errors(tmp_path, monkeypatch, status, calls):
    seen = []

    def urlopen(url, **kwargs):
        seen.append(url)
        if len(seen) == 1:
            raise urllib.error.HTTPError(url, status, "error", {}, None)
        return io.BytesIO(b"rows")

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)
    digest = hashlib.sha256(b"rows").hexdigest()
    if status == 404:
        with pytest.raises(urllib.error.HTTPError):
            fetch_raw("https://example.com", tmp_path / "raw.csv", digest)
    else:
        assert (
            fetch_raw("https://example.com", tmp_path / "raw.csv", digest).read_bytes() == b"rows"
        )
    assert len(seen) == calls
