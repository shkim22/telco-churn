# Telco churn: from notebook to monitored service

Predicts which telecom customers are about to leave and which are worth contacting, then ships, tracks and monitors the model that does it. Built on IBM's public Telco dataset: 7,043 customers, 26.5% of whom left.

## The problem

Contacting every customer wastes money on people who were staying anyway. Contacting only month-to-month customers, the obvious rule, still means calling more than half of them. A useful model has to do two things: rank customers well, and give probabilities accurate enough to weigh against the cost of an offer.

## Results

Measured on 1,409 customers held out from training.

- **Ranking:** ROC AUC 0.849 (95% CI 0.829 to 0.870).
- **Targeting:** the top 20% of scores contain 51% of the customers who left, 2.6 times better than picking at random.
- **Calibration:** average predicted churn is 26.8%, against 26.5% actual.

![Left: predicted churn closely matches observed churn in every decile. Right: the model finds more churners than contract type alone at the same number of customers contacted.](docs/results.png)

The simple model won. In repeated cross-validation, logistic regression with splines tied a tuned LightGBM:

| Model | ROC AUC | PR AUC |
|---|---|---|
| Contract type only | 0.739 | 0.416 |
| Logistic regression | 0.844 | 0.659 |
| **Logistic regression with splines** | **0.849** | **0.671** |
| LightGBM, defaults | 0.834 | 0.645 |
| LightGBM, tuned over 40 trials | 0.849 | 0.669 |

The full analysis is in [the notebook](notebooks/01_churn_exploration.ipynb).

## How it works

```mermaid
flowchart TB
    subgraph build["Build, on a laptop"]
        direction LR
        data["Raw data"] --> train["Train and<br/>check quality"] --> mlflow[("MLflow")] -->|promote| champion["Champion"]
    end
    subgraph ship["Ship, on GitHub Actions"]
        direction LR
        release["Release"] --> verify["Test code and<br/>re-score model"] --> image["Build and<br/>test image"] --> registry[("Image<br/>registry")]
    end
    subgraph run["Run and monitor"]
        direction LR
        api["FastAPI<br/>service"] --> log[("Prediction<br/>log")] --> monitor["Drift and<br/>performance"] --> act["Retrain or<br/>roll back"]
        outcomes["Who actually<br/>left"] --> monitor
    end
    build --> ship --> run
```

**Status:** the build and ship stages have run for real. The service has only run in tests and CI, not on a host, so monitoring has only seen simulated traffic. Rolling back a deployed image is built but has not been needed yet.

## Decisions worth explaining

- **No class weighting or SMOTE.** Both distort probabilities, and the contact decision depends on them.
- **Promotion is separate from training.** Training never touches production. A run must pass the quality gate and not be clearly worse than the current champion.
- **A release is one commit plus one model.** The image is built from the commit that trained the model, so training and serving always share the same feature code.
- **Rollback is designed to reuse the old image,** so nothing is rebuilt during an incident.
- **Drift is measured by size, not significance.** With enough traffic, a significance test flags shifts too small to matter.
- **Live AUC is not compared with training AUC.** It falls when customers become more alike, even if the model is fine. An early version raised false alarms in about half of simulated runs for this reason. It now compares against the AUC the model expects for the same customers.

## What it does not do

- **Prove that offers work.** The model ranks who is likely to leave, not who an offer would keep. That needs a randomized test.
- **Decide who to contact, yet.** The offer costs in `config/policy.yaml` are placeholders.
- **Test on the future.** The data is one undated snapshot, so expect live performance to be lower.

The project structure follows the [MLOps for Data Scientists](https://futureproofds.com/blog/mlops-for-data-scientists/1-notebooks-dont-ship) series by Andres Vourakis, with changes where the design above differs.

---

# Guide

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

## Monitor it

Logging is off by default, because the log holds customer attributes such as gender and services. To turn it on, set a path:

```bash
PREDICTION_LOG=data/05_monitoring/predictions.jsonl uv run uvicorn telco_churn.api.main:app
```

Each prediction gets a random `prediction_id`, returned to the caller and written to the log. The log never holds customer IDs. Keep the `prediction_id` with your customer record so the outcome can be matched later.

```bash
uv run scripts/monitor.py data/05_monitoring/predictions.jsonl --days 7
uv run scripts/monitor.py data/05_monitoring/predictions.jsonl --outcomes outcomes.csv
```

`outcomes.csv` needs two columns: `prediction_id`, and `churned` (Yes or No). The script writes `reports/monitoring.html` and exits with 2 on an alert, so a scheduler can act on it. Thresholds are in `config/monitoring.yaml`.

To see what it catches, simulate traffic:

```bash
uv run scripts/simulate_traffic.py behaviour_change
uv run scripts/monitor.py data/05_monitoring/simulated/behaviour_change/predictions.jsonl \
  --outcomes data/05_monitoring/simulated/behaviour_change/outcomes.csv
```

Share of 40 simulated runs that raised an alert, with 2,000 predictions each:

| Scenario | Drift alert | Performance alert |
|---|---|---|
| `stable` | 0% | 0% |
| `customer_mix`: more new, month-to-month customers | 100% | 0% |
| `behaviour_change`: contract customers start leaving | 0% | 100% |

The last row matters most. When customers look the same but behave differently, only real outcomes show it.

- **A drift alert means look, not retrain.** In `customer_mix` the model still works.
- **A performance alert means act.** Retrain on newer data, or roll back if it started with a new release.
- **AUC is judged against what the model expects for the same customers,** not its training score. AUC falls when customers are more alike, even if the model is fine.
- **Offers distort outcomes.** A customer who stays because of an offer looks like a wrong prediction. Leave a random group uncontacted, and check performance on that group.

## Layout

| Path | What is there |
|---|---|
| `src/telco_churn/data.py` | Download, validation, cleaning, train/test split |
| `src/telco_churn/features.py` | Feature transformations |
| `src/telco_churn/train.py` | Fit, cross-validate, evaluate, quality gate |
| `src/telco_churn/tracking.py` | Log to MLflow, promote, export |
| `src/telco_churn/release.py` | Publish the champion as a GitHub release |
| `src/telco_churn/prediction_log.py` | Record predictions without customer IDs |
| `src/telco_churn/monitoring.py` | Drift and performance checks |
| `src/telco_churn/report.py` | HTML monitoring report |
| `src/telco_churn/policy.py` | Expected value of contacting a customer |
| `src/telco_churn/predict.py` | Load the model and score customers |
| `src/telco_churn/api/` | FastAPI service: `main.py`, `routes.py`, `schemas.py` |
| `scripts/` | Thin command-line entry points for schedulers |
| `config/train.yaml` | Data source, split, model settings, quality gate |
| `config/monitoring.yaml` | Alert thresholds |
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
- Scores for customers in the training data look better than they would for new customers.
