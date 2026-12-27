"""Record predictions for monitoring, without customer IDs."""

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from telco_churn.data import make_features


def new_ids(count: int) -> list[str]:
    """Random IDs the caller can keep, to match outcomes to predictions later."""
    return [str(uuid.uuid4()) for _ in range(count)]


def to_records(
    prediction_ids: list[str],
    customers: pd.DataFrame,
    scores: pd.DataFrame,
    model_version: str,
    **extra,
) -> list[dict]:
    at = datetime.now(UTC).isoformat(timespec="seconds")
    features = make_features(customers).to_dict(orient="records")
    return [
        {
            "prediction_id": prediction_id,
            "at": at,
            "model_version": model_version,
            "churn_probability": float(p),
            "contact": bool(contact),
            "features": row,
            **extra,
        }
        for prediction_id, p, contact, row in zip(
            prediction_ids, scores["churn_probability"], scores["contact"], features, strict=True
        )
    ]


class PredictionLog:
    """Append predictions to a JSON Lines file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()  # fail now, not on the first request
        self._lock = threading.Lock()

    def write(self, records: list[dict]) -> None:
        text = "".join(json.dumps(r) + "\n" for r in records)
        with self._lock, self.path.open("a") as file:
            file.write(text)
