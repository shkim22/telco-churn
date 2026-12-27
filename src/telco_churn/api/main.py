"""Create the app: uv run uvicorn telco_churn.api.main:app"""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from telco_churn.api.routes import router
from telco_churn.policy import Policy
from telco_churn.predict import load_model
from telco_churn.prediction_log import PredictionLog

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load everything once. A missing or broken model stops the service from starting."""
    model_dir = Path(os.environ.get("MODEL_DIR", "models"))
    policy_path = Path(os.environ.get("POLICY_PATH", "config/policy.yaml"))
    app.state.model = load_model(model_dir / "model.joblib")
    app.state.metadata = json.loads((model_dir / "metadata.json").read_text())
    app.state.model_version = app.state.metadata["model_version"]
    app.state.policy = Policy(**yaml.safe_load(policy_path.read_text()))
    # Off unless a path is set, because the log holds customer attributes.
    log_path = os.environ.get("PREDICTION_LOG")
    app.state.prediction_log = PredictionLog(log_path) if log_path else None
    yield


app = FastAPI(title="Telco churn", version="0.1.0", lifespan=lifespan)
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """Say which field is wrong without echoing the submitted values back."""
    detail = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})
