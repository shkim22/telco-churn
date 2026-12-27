"""Endpoints. All scoring logic lives in telco_churn.predict."""

import logging
import time

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from telco_churn.api.schemas import Health, PredictionRequest, PredictionResponse
from telco_churn.data import DataValidationError
from telco_churn.predict import score
from telco_churn.prediction_log import new_ids, to_records

logger = logging.getLogger("telco_churn.api")
router = APIRouter()


@router.get("/health")
def health(request: Request) -> Health:
    state = request.app.state
    return Health(
        status="ok",
        model_version=state.model_version,
        run_id=state.metadata["run_id"],
        git_commit=state.metadata["git_commit"],
        trained_at=state.metadata["trained_at"],
        roc_auc=state.metadata["metrics"]["test_roc_auc"],
        prediction_logging=state.prediction_log is not None,
    )


@router.post("/predict")
def predict(body: PredictionRequest, request: Request) -> PredictionResponse:
    state = request.app.state
    start = time.perf_counter()
    customers = pd.DataFrame([c.model_dump() for c in body.customers])
    try:
        result = score(state.model, customers, state.policy)
    except DataValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    result.insert(0, "prediction_id", new_ids(len(result)))
    if state.prediction_log:
        try:
            state.prediction_log.write(
                to_records(result["prediction_id"].tolist(), customers, result, state.model_version)
            )
        except OSError:
            logger.exception("could not log predictions")  # still answer the caller
    # Counts and timing only: customer data goes to the prediction log, never here.
    logger.info(
        "predict customers=%d contact=%d model=%s ms=%.1f",
        len(result),
        result["contact"].sum(),
        state.model_version,
        (time.perf_counter() - start) * 1000,
    )
    return PredictionResponse(
        model_version=state.model_version, predictions=result.to_dict(orient="records")
    )
