"""Check that models/ holds the model its metadata describes: uv run scripts/verify_model.py

Scores the held-out test set again. Fails if the results differ from the recorded
ones, or if the model misses the quality gate.
"""

import json
from pathlib import Path

import yaml

from telco_churn import data
from telco_churn.predict import load_model
from telco_churn.train import evaluate

TOLERANCE = 1e-6


def verify(model_dir: Path, config: dict) -> dict[str, float]:
    recorded = json.loads((model_dir / "metadata.json").read_text())["metrics"]
    source = config["data"]
    path = data.fetch_raw(source["url"], source["raw_path"], source["sha256"])
    X, y = data.load_training_data(path)
    _, X_test, _, y_test = data.split(X, y, **config["split"])

    actual = evaluate(load_model(model_dir / "model.joblib"), X_test, y_test)
    for name, value in actual.items():
        if abs(value - recorded[name]) > TOLERANCE:
            raise SystemExit(f"{name} is {value:.6f}, but metadata says {recorded[name]:.6f}")
    minimum = config["quality_gate"]["min_roc_auc"]
    if actual["test_roc_auc"] < minimum:
        raise SystemExit(f"test_roc_auc {actual['test_roc_auc']:.4f} is below {minimum}")
    return actual


if __name__ == "__main__":
    metrics = verify(Path("models"), yaml.safe_load(Path("config/train.yaml").read_text()))
    print(f"verified: test_roc_auc {metrics['test_roc_auc']:.4f} matches the metadata")
