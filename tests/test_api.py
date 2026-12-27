import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from telco_churn.api.main import app
from telco_churn.api.schemas import Customer
from telco_churn.data import CATEGORIES, NUMERIC
from telco_churn.predict import load_model, score

ROOT = Path(__file__).parents[1]


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("POLICY_PATH", str(ROOT / "config/policy.yaml"))
    with TestClient(app) as client:
        yield client


@pytest.fixture
def body():
    return json.loads((ROOT / "examples/request.json").read_text())


def test_schema_matches_training_data():
    properties = Customer.model_json_schema()["properties"]
    assert set(properties) == {"customerID", *NUMERIC, *CATEGORIES}
    assert {c: set(properties[c]["enum"]) for c in CATEGORIES} == CATEGORIES


def test_health_identifies_the_model(client):
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["model_version"] == "1-abcdef12"
    assert health["run_id"] == "abcdef12"
    assert health["git_commit"] == "0123abc"


def test_api_matches_batch_scoring(client, model_dir, body):
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    model = load_model(model_dir / "model.joblib")
    expected = score(model, pd.DataFrame(body["customers"]), app.state.policy)
    actual = pd.DataFrame(response.json()["predictions"]).drop(columns="prediction_id")
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.parametrize(
    "field, value",
    [("Contract", "Weekly"), ("tenure", -1), ("tenure", "ten"), ("MonthlyCharges", None)],
)
def test_bad_field_is_named_but_not_echoed(client, body, field, value):
    body["customers"][1][field] = value
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "customers", 1, field]
    assert "input" not in error


def test_infinite_number_is_rejected(client, body):
    text = json.dumps(body).replace("29.85", "1e999")
    assert "1e999" in text
    response = client.post("/predict", content=text, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_duplicate_ids_are_rejected(client, body):
    body["customers"][1] = body["customers"][0]
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    assert "customerID" in response.json()["detail"]


@pytest.mark.parametrize("count", [0, 1001])
def test_batch_size_limits(client, body, count):
    response = client.post("/predict", json={"customers": body["customers"][:1] * count})
    assert response.status_code == 422


def test_service_does_not_start_without_a_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError), TestClient(app):
        pass


def test_predictions_are_logged_without_customer_ids(model_dir, body, tmp_path, monkeypatch):
    log = tmp_path / "logs/predictions.jsonl"
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("POLICY_PATH", str(ROOT / "config/policy.yaml"))
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    with TestClient(app) as client:
        assert client.get("/health").json()["prediction_logging"] is True
        returned = client.post("/predict", json=body).json()["predictions"]
        records = [json.loads(line) for line in log.read_text().splitlines()]
        assert [r["prediction_id"] for r in records] == [p["prediction_id"] for p in returned]
        assert records[0]["churn_probability"] == returned[0]["churn_probability"]
        assert not any(c["customerID"] in log.read_text() for c in body["customers"])

        def broken(records):
            raise OSError("disk full")

        monkeypatch.setattr(app.state.prediction_log, "write", broken)
        assert client.post("/predict", json=body).status_code == 200


def test_logging_is_off_by_default(client):
    assert client.get("/health").json()["prediction_logging"] is False
