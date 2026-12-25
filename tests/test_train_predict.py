import pandas as pd
import pytest

from telco_churn.policy import Policy
from telco_churn.predict import load_model, score
from telco_churn.train import QualityGateError, run

POLICY = Policy(save_rate=0.2, offer_cost=40, margin=0.6, horizon_months=12)


def test_train_save_load_score(config, customers, tmp_path):
    metadata = run(config)
    assert metadata["metrics"]["roc_auc"] > 0.7
    model = load_model(tmp_path / "models/model.joblib")

    result = score(model, customers.drop(columns="Churn"), POLICY)
    assert result["customerID"].tolist() == customers["customerID"].tolist()
    assert result["churn_probability"].between(0, 1).all()
    assert (result["contact"] == (result["expected_value"] > 0)).all()


def test_score_does_not_depend_on_the_batch(config, customers, tmp_path):
    run(config)
    model = load_model(tmp_path / "models/model.joblib")
    batch = score(model, customers, POLICY)
    alone = score(model, customers.iloc[[7]], POLICY)
    pd.testing.assert_frame_equal(alone, batch.iloc[[7]].reset_index(drop=True))


def test_weak_model_is_not_saved(config, tmp_path):
    config["quality_gate"]["min_roc_auc"] = 0.999
    with pytest.raises(QualityGateError):
        run(config)
    assert not (tmp_path / "models/model.joblib").exists()
