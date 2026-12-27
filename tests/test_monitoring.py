import json

import numpy as np
import pandas as pd
import pytest

from telco_churn.data import make_features
from telco_churn.monitoring import (
    build_reference,
    check_drift,
    check_performance,
    expected_auc,
    load_predictions,
    psi,
)
from telco_churn.report import render

CONFIG = {
    "psi_watch": 0.1,
    "psi_alert": 0.2,
    "min_predictions": 100,
    "min_churners": 50,
    "max_auc_drop": 0.03,
    "max_calibration_gap": 0.05,
}


def test_psi_by_hand():
    assert psi([50, 50], [500, 500]) == pytest.approx(0)
    # (0.8 - 0.5) * ln(0.8 / 0.5) + (0.2 - 0.5) * ln(0.2 / 0.5) = 0.4159
    assert psi([50000, 50000], [80000, 20000]) == pytest.approx(0.4159, abs=1e-3)
    assert np.isfinite(psi([100, 0], [0, 100]))


@pytest.fixture
def live(customers):
    X = make_features(customers)
    scores = np.linspace(0.01, 0.99, len(X))
    return X.assign(churn_probability=scores), build_reference(X, scores)


def test_same_data_is_not_drift(live):
    frame, reference = live
    assert {c.status for c in check_drift(frame, reference, CONFIG)} == {"ok"}


def test_shifted_columns_alert_and_others_do_not(live):
    frame, reference = live
    frame["Contract"] = "Month-to-month"
    frame["MonthlyCharges"] += 40
    alerts = {c.name for c in check_drift(frame, reference, CONFIG) if c.status == "alert"}
    assert alerts == {"Contract", "MonthlyCharges"}


def test_small_samples_are_not_judged(live):
    frame, reference = live
    (check,) = check_drift(frame.head(20), reference, CONFIG)
    assert check.status == "not enough data"


def outcomes_case(n=4000, flip=0.0, bias=0.0):
    rng = np.random.default_rng(1)
    p = rng.beta(1, 2, n)
    y = rng.random(n) < np.clip(p + bias, 0, 1)
    y = np.where(rng.random(n) < flip, rng.random(n) < y.mean(), y)
    ids = [str(i) for i in range(n)]
    predictions = pd.DataFrame({"prediction_id": ids, "churn_probability": p})
    return predictions, pd.DataFrame({"prediction_id": ids, "churned": np.where(y, "Yes", "No")})


def statuses(predictions, outcomes):
    return {c.name: c.status for c in check_performance(predictions, outcomes, CONFIG)}


def test_performance_alerts_on_the_right_problem():
    predictions, outcomes = outcomes_case()
    assert statuses(predictions, outcomes) == {"ROC AUC": "ok", "calibration": "ok"}
    # Outcomes scrambled at the same churn rate: ranking breaks, calibration does not.
    assert statuses(*outcomes_case(flip=0.5)) == {
        "ROC AUC": "alert",
        "calibration": "ok",
    }
    assert statuses(*outcomes_case(bias=0.15))["calibration"] == "alert"


def test_few_outcomes_are_not_judged():
    predictions, outcomes = outcomes_case()
    assert statuses(predictions, outcomes.head(60)) == {"performance": "not enough data"}


def test_outcomes_must_be_yes_or_no():
    predictions, outcomes = outcomes_case(n=300)
    with pytest.raises(ValueError, match="Yes or No"):
        check_performance(predictions, outcomes.assign(churned=1), CONFIG)


def test_load_filters_by_model_and_age(tmp_path):
    def record(version, at):
        return {
            "prediction_id": at,
            "at": at,
            "model_version": version,
            "churn_probability": 0.5,
            "features": {"tenure": 1.0},
        }

    log = tmp_path / "log.jsonl"
    rows = [
        record("1", "2020-01-01T00:00:00+00:00"),
        record("1", "2999-01-01T00:00:00+00:00"),
        record("2", "2999-01-01T00:00:00+00:00"),
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(load_predictions(log, "1")) == 2
    recent = load_predictions(log, "1", days=7)
    assert recent["prediction_id"].tolist() == ["2999-01-01T00:00:00+00:00"]
    assert recent["tenure"].tolist() == [1.0]


def test_report_labels_simulated_data(live):
    frame, reference = live
    drift = check_drift(frame, reference, CONFIG)
    assert "Simulated traffic" in render("t", "s", drift, [], simulated=True)
    assert "Simulated traffic" not in render("t", "s", drift, [], simulated=False)


def test_expected_auc():
    assert expected_auc(np.array([0.0, 1.0])) == 1.0
    assert expected_auc(np.full(10, 0.3)) == pytest.approx(0.5)


def test_harder_customers_alone_do_not_trigger_an_alert():
    predictions, outcomes = outcomes_case(n=20000)
    similar = predictions[predictions["churn_probability"].between(0.3, 0.5)]
    assert expected_auc(similar["churn_probability"].to_numpy()) < 0.6
    assert statuses(similar, outcomes) == {"ROC AUC": "ok", "calibration": "ok"}
