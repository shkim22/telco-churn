"""Log runs to MLflow, promote one to champion, and export the champion for serving.

Uses MLFLOW_TRACKING_URI if set, otherwise mlflow.db in the working directory.
"""

import getpass
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import sklearn
from matplotlib.figure import Figure
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.calibration import calibration_curve

from telco_churn.train import TrainResult, train

EXPERIMENT = "telco-churn"
MODEL_NAME = "churn-predictor"
CHAMPION = "champion"
REFERENCE_FILE = "monitoring_reference.json"
# How much worse than the champion a new model's cv_log_loss may be.
MAX_LOG_LOSS_INCREASE = 0.005
# SplineTransformer stores these. Listing them avoids pickle, which can run code when loaded.
TRUSTED_TYPES = [
    "scipy.interpolate._bsplines.BSpline",
    "scipy.interpolate._bsplines._BSpline",
]


class PromotionError(RuntimeError):
    """The run cannot become champion."""


def _git(*args: str) -> str:
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip()


def _calibration_plot(result: TrainResult) -> Figure:
    p = result.model.predict_proba(result.X_test)[:, 1]
    observed, predicted = calibration_curve(result.y_test, p, n_bins=10, strategy="quantile")
    figure = Figure(figsize=(4.5, 4.5), layout="constrained")
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linewidth=1)
    ax.plot(predicted, observed, "o-", color="#257de0", linewidth=2)
    ax.set(title="Calibration on the test set", xlabel="Predicted churn", ylabel="Observed churn")
    return figure


def track(config: dict, note: str = "") -> tuple[str, TrainResult]:
    """Train and log one run. Return its ID and the result."""
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.set_tags(
            {
                "author": getpass.getuser(),
                "note": note,
                "git_commit": _git("rev-parse", "HEAD"),
                "uncommitted_changes": str(bool(_git("status", "--porcelain"))),
                "python": platform.python_version(),
                "scikit-learn": sklearn.__version__,
            }
        )
        mlflow.log_params({f"model.{k}": v for k, v in config["model"].items()})
        mlflow.log_params({f"split.{k}": v for k, v in config["split"].items()})
        mlflow.log_param("data.sha256", config["data"]["sha256"])
        mlflow.log_dict(config, "config.yaml")
        if Path("uv.lock").exists():
            mlflow.log_artifact("uv.lock")

        result = train(config)
        mlflow.log_param("features", ",".join(result.X_test.columns))
        mlflow.log_metrics(result.metrics)
        mlflow.set_tag("quality_gate", "passed" if result.passed_gate else "failed")
        mlflow.log_dict(result.reference, REFERENCE_FILE)
        mlflow.log_figure(_calibration_plot(result), "calibration.png")
        mlflow.sklearn.log_model(
            result.model,
            name="model",
            input_example=result.X_test.head(3),
            pyfunc_predict_fn="predict_proba",
            skops_trusted_types=TRUSTED_TYPES,
        )
    return run.info.run_id, result


def champion_version():
    """Return the champion's registry entry, or None if nothing is promoted yet."""
    try:
        return MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION)
    except MlflowException as error:
        if error.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def promote(run_id: str, allow_worse: bool = False) -> str:
    """Point @champion at a run's model and return its version.

    A run is registered the first time it is promoted. Promoting an earlier run
    again reuses its version, which is how to roll back.

    Refuses a new model clearly worse than the champion, unless allow_worse is set.
    Rolling back is always allowed.
    Scores are only comparable when both runs used the same data and split.
    """
    client = MlflowClient()
    candidate = client.get_run(run_id).data
    gate = candidate.tags.get("quality_gate")
    if gate != "passed":
        raise PromotionError(f"run {run_id} has quality gate status {gate!r}, not 'passed'")

    existing = client.search_model_versions(f"name='{MODEL_NAME}' and run_id='{run_id}'")
    current = champion_version()
    if current and not existing and not allow_worse:
        champion = client.get_run(current.run_id).data
        same = ("data.sha256", "split.test_size", "split.seed")
        if all(candidate.params[k] == champion.params[k] for k in same):
            increase = candidate.metrics["cv_log_loss"] - champion.metrics["cv_log_loss"]
            if increase > MAX_LOG_LOSS_INCREASE:
                raise PromotionError(f"cv_log_loss is {increase:.4f} worse than the champion's")

    if existing:
        version = existing[0].version
    else:
        version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME).version
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    return str(version)


def _load_reference(run_id: str) -> dict | None:
    """Return the run's monitoring profile, or None for runs older than monitoring."""
    if REFERENCE_FILE not in {f.path for f in MlflowClient().list_artifacts(run_id)}:
        return None
    return mlflow.artifacts.load_dict(f"runs:/{run_id}/{REFERENCE_FILE}")


def export_champion(output_dir: str | Path) -> dict:
    """Write the champion as plain files, so serving does not need MLflow."""
    entry = champion_version()
    if entry is None:
        raise PromotionError("no champion yet: run scripts/promote.py first")
    run = MlflowClient().get_run(entry.run_id)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{entry.version}")

    trained_at = datetime.fromtimestamp(run.info.start_time / 1000, UTC)
    metadata = {
        # Version numbers restart in every MLflow store, so include part of the run ID.
        "model_version": f"{entry.version}-{entry.run_id[:8]}",
        "run_id": entry.run_id,
        "git_commit": run.data.tags["git_commit"],
        "uncommitted_changes": run.data.tags["uncommitted_changes"] == "True",
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "metrics": run.data.metrics,
        "params": run.data.params,
        "reference": _load_reference(entry.run_id),
    }
    save_bundle(model, metadata, output_dir)
    return metadata


def save_bundle(model, metadata: dict, output_dir: str | Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
