import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from telco_churn.api.main import app
from telco_churn.api.schemas import Customer
from telco_churn.data import CATEGORIES, NUMERIC
from telco_churn.predict import load_model, score
from telco_churn.train import run

ROOT = Path(__file__).parents[1]


@pytest.fixture
def client(config, monkeypatch):
    run(config)
    monkeypatch.setenv("MODEL_DIR", config["output_dir"])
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
    assert len(health["model_version"]) == 12
    assert health["trained_at"]


def test_api_matches_batch_scoring(client, config, body):
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    model = load_model(Path(config["output_dir"]) / "model.joblib")
    expected = score(model, pd.DataFrame(body["customers"]), app.state.policy)
    pd.testing.assert_frame_equal(pd.DataFrame(response.json()["predictions"]), expected)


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
