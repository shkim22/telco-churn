# telco-churn

Predicts which telecom customers will leave, and which are worth contacting. Logistic regression with spline terms on the public IBM Telco dataset. Held-out ROC AUC: 0.849.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Run commands from the repo root.

```bash
uv sync                                          # install from the lockfile
uv run scripts/train.py                          # download data, train, save to models/
uv run scripts/predict.py data/01_raw/telco.csv  # score a CSV into data/04_predictions/
uv run pytest                                    # tests; no network needed
uv run ruff check .                              # lint
```

Use `uv sync --no-dev` where only training and scoring are needed.

## Serve it

```bash
docker build -t telco-churn .            # installs, trains, and checks the quality gate
docker run -p 8000:8000 telco-churn
curl --json @examples/request.json localhost:8000/predict
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | Scores 1 to 1,000 customers. Bad input gets a 422 naming the field |
| `GET /health` | Model version, training date and held-out ROC AUC |
| `GET /docs` | Interactive docs |

Without Docker: `uv run uvicorn telco_churn.api.main:app`, after training. For large files, use `scripts/predict.py` rather than the API.

The service has no authentication. Do not expose it to the internet as is.

To change the offer economics without rebuilding, mount a file over `/app/config/policy.yaml`.

## Layout

| Path | What is there |
|---|---|
| `src/telco_churn/data.py` | Download, validation, cleaning, train/test split |
| `src/telco_churn/features.py` | Feature transformations |
| `src/telco_churn/train.py` | Fit, evaluate, quality gate, save |
| `src/telco_churn/policy.py` | Expected value of contacting a customer |
| `src/telco_churn/predict.py` | Load the model and score customers |
| `src/telco_churn/api/` | FastAPI service: `main.py`, `routes.py`, `schemas.py` |
| `scripts/` | Thin command-line entry points for schedulers |
| `config/train.yaml` | Data source, split, model settings, quality gate |
| `config/policy.yaml` | Offer economics. **Placeholders: replace before use** |
| `notebooks/` | Exploration. Imports from `src/`, never the reverse |
| `data/01_raw/` | Source data, never edited. Not in git |
| `models/` | `model.joblib` and `metadata.json`. Not in git |

`data/02_interim` and `data/03_processed` are unused for now: features are built in memory.

## Behaviour to know about

- Training stops if the raw file's checksum changes. For new data, update `sha256` in `config/train.yaml`.
- Training saves nothing if held-out ROC AUC is below `min_roc_auc`.
- Scoring rejects the whole file if a column is missing or a value is unexpected, such as a new contract type.
- Scoring refuses a model saved by a different scikit-learn version. Retrain after upgrading.
- Only load `model.joblib` files you trained: joblib files can run code when opened.

## Limits

- The data is one undated snapshot, so there is no train-on-past, test-on-future check.
- The model ranks who is likely to leave, not who an offer would keep.
- Scores for customers in the training data look better than they would for new customers.
