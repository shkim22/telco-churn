# telco-churn

Predicts which telecom customers will leave, and which are worth contacting. Logistic regression with spline terms on the public IBM Telco dataset. Held-out ROC AUC: 0.849.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Run commands from the repo root.

```bash
uv sync                                          # install from the lockfile
uv run scripts/train.py --note "baseline"        # download data, train, log a run to MLflow
uv run scripts/promote.py RUN_ID                 # make that run the champion
uv run scripts/export_champion.py                # write the champion to models/
uv run scripts/predict.py data/01_raw/telco.csv  # score a CSV into data/04_predictions/
```

Checks: `uv run pytest` and `uv run ruff check .`. Tests need no network.

## Experiments

```bash
uv run scripts/train.py --set model.alpha=10 --note "stronger penalty"
uv run mlflow ui                                 # compare runs at localhost:5000
```

- **Compare runs on `cv_log_loss`.** Use the `test_` metrics only to check the winner. Picking by test score makes that score look better than it is.
- **Commit before a run you might ship.** Each run records its git commit, and flags uncommitted changes.
- **Training never changes production.** Only `promote.py` moves `@champion`, and it refuses runs that failed the quality gate or score clearly worse than the champion.
- **To roll back,** promote the earlier run again, then release it.

Runs are stored in `mlflow.db` and `mlruns/` on your machine, not in git. Set `MLFLOW_TRACKING_URI` to use a shared server. MLflow sends anonymous usage data by default; set `MLFLOW_DISABLE_TELEMETRY=true` to stop it.

## Serve it

Promote and export a champion first. The image ships whatever is in `models/`.

```bash
docker build -t telco-churn .
docker run -p 8000:8000 telco-churn
curl --json @examples/request.json localhost:8000/predict
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | Scores 1 to 1,000 customers. Bad input gets a 422 naming the field |
| `GET /health` | Model version, MLflow run, git commit, training date and held-out ROC AUC |
| `GET /docs` | Interactive docs |

Without Docker: `uv run uvicorn telco_churn.api.main:app`, after exporting a champion. For large files, use `scripts/predict.py` rather than the API.

The service has no authentication. Do not expose it to the internet as is.

To change the offer economics without rebuilding, mount a file over `/app/config/policy.yaml`.

## Deploy it

```bash
uv run scripts/release.py    # after promoting a run trained on main
gh run watch                 # follow the deployment
```

`release.py` publishes the champion as a GitHub release. The `deploy` workflow then:

1. Runs the tests, and re-scores the held-out data to confirm the model matches its recorded metrics.
2. Builds the image from the commit that trained the model, and checks it serves that model.
3. Pushes `ghcr.io/shkim22/telco-churn:model-<version>` and points `:champion` at it.

If any step fails, `:champion` stays where it was. Releasing an earlier champion again reuses its image, so a rollback does not rebuild.

A code change needs a new model: merge it, then train, promote and release. Images are not run anywhere yet. To run one:

```bash
gh auth refresh -s read:packages
gh auth token | docker login ghcr.io -u shkim22 --password-stdin
docker run --platform linux/amd64 --pull always -p 8000:8000 ghcr.io/shkim22/telco-churn:champion
```

## Layout

| Path | What is there |
|---|---|
| `src/telco_churn/data.py` | Download, validation, cleaning, train/test split |
| `src/telco_churn/features.py` | Feature transformations |
| `src/telco_churn/train.py` | Fit, cross-validate, evaluate, quality gate |
| `src/telco_churn/tracking.py` | Log to MLflow, promote, export |
| `src/telco_churn/release.py` | Publish the champion as a GitHub release |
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
- A run below `min_roc_auc` is logged and exits with an error, and cannot be promoted.
- Scoring rejects the whole file if a column is missing or a value is unexpected, such as a new contract type.
- Scoring refuses a model saved by a different scikit-learn version. Retrain after upgrading. Building the image checks this.
- Only load `model.joblib` files you trained: joblib files can run code when opened.

## Limits

- The data is one undated snapshot, so there is no train-on-past, test-on-future check.
- The model ranks who is likely to leave, not who an offer would keep.
- Scores for customers in the training data look better than they would for new customers.
