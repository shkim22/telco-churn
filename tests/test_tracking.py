import json

import mlflow
import numpy as np
import pytest

from telco_churn.data import make_features
from telco_churn.predict import load_model
from telco_churn.tracking import PromotionError, champion_version, export_champion, promote, track


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A throwaway MLflow store, so tests never touch the real one."""
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    yield
    mlflow.set_tracking_uri(previous)


def test_track_promote_export_and_roll_back(store, config, customers, tmp_path):
    with pytest.raises(PromotionError, match="no champion"):
        export_champion(tmp_path / "out")

    first, result = track(config, note="first")
    run = mlflow.get_run(first)
    assert run.data.params["model.alpha"] == "1.0"
    assert run.data.params["data.sha256"] == config["data"]["sha256"]
    assert run.data.tags["note"] == "first"
    assert run.data.metrics == pytest.approx(result.metrics)
    assert champion_version() is None, "training alone must not change production"

    config["model"]["alpha"] = (
        2.0  # scores better here, so returning to the first is a rollback to a worse model
    )
    second, _ = track(config)
    assert promote(first) == "1"
    assert promote(second) == "2"
    assert promote(first) == "1", "rolling back reuses the original version"
    assert champion_version().run_id == first

    export_champion(tmp_path / "out")
    metadata = json.loads((tmp_path / "out/metadata.json").read_text())
    assert metadata["model_version"] == f"1-{first[:8]}"
    assert metadata["reference"] == result.reference
    exported = load_model(tmp_path / "out/model.joblib")
    X = make_features(customers)
    np.testing.assert_array_equal(exported.predict_proba(X), result.model.predict_proba(X))


def test_failed_run_is_logged_but_cannot_be_promoted(store, config):
    config["quality_gate"]["min_roc_auc"] = 0.999
    run_id, _ = track(config)
    assert mlflow.get_run(run_id).data.tags["quality_gate"] == "failed"
    with pytest.raises(PromotionError, match="failed"):
        promote(run_id)
    assert champion_version() is None


def test_clearly_worse_model_needs_an_override(store, config):
    good, _ = track(config)
    promote(good)
    config["model"]["alpha"] = 1e6  # shrinks every coefficient to about zero
    config["quality_gate"]["min_roc_auc"] = 0.0
    worse, _ = track(config)
    with pytest.raises(PromotionError, match="worse than the champion"):
        promote(worse)
    assert champion_version().run_id == good
    promote(worse, allow_worse=True)
    assert champion_version().run_id == worse
