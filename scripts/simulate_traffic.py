"""Make simulated predictions and outcomes, to see what monitoring catches.

uv run scripts/simulate_traffic.py SCENARIO

stable            customers like the training data
customer_mix      many more new, month-to-month customers
behaviour_change  the same customers, but a quarter of contract customers who
                  would have stayed now leave
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from telco_churn import data
from telco_churn.policy import Policy
from telco_churn.predict import load_model, score
from telco_churn.prediction_log import PredictionLog, new_ids, to_records

SCENARIOS = ("stable", "customer_mix", "behaviour_change")


def simulate(customers: pd.DataFrame, scenario: str, rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weights = np.ones(len(customers))
    if scenario == "customer_mix":
        new = (customers["Contract"] == "Month-to-month") & (customers["tenure"] <= 12)
        weights[new] = 4
    picked = rng.choice(len(customers), rows, p=weights / weights.sum())
    sample = customers.iloc[picked].reset_index(drop=True)
    sample[data.ID] = [f"SIM-{i}" for i in range(rows)]
    if scenario == "behaviour_change":
        leaves = (sample["Contract"] != "Month-to-month") & (rng.random(rows) < 0.25)
        sample.loc[leaves, data.TARGET] = "Yes"
    return sample


parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("scenario", choices=SCENARIOS)
parser.add_argument("--rows", type=int, default=2000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output", type=Path, default=Path("data/05_monitoring/simulated"))

if __name__ == "__main__":
    args = parser.parse_args()
    config = yaml.safe_load(Path("config/train.yaml").read_text())
    source = config["data"]
    raw = pd.read_csv(data.fetch_raw(source["url"], source["raw_path"], source["sha256"]))
    # Draw from held-out customers, so the model has not seen them.
    X, y = data.make_features(raw), data.make_target(raw)
    held_out = data.split(X, y, **config["split"])[1].index
    customers = simulate(raw.loc[held_out], args.scenario, args.rows, args.seed)

    policy = Policy(**yaml.safe_load(Path("config/policy.yaml").read_text()))
    scores = score(load_model("models/model.joblib"), customers, policy)
    version = json.loads(Path("models/metadata.json").read_text())["model_version"]
    ids = new_ids(len(customers))

    folder = args.output / args.scenario
    log = folder / "predictions.jsonl"
    folder.mkdir(parents=True, exist_ok=True)
    log.write_text("")  # each run replaces the last
    PredictionLog(log).write(to_records(ids, customers, scores, version, simulated=True))
    outcomes = pd.DataFrame({"prediction_id": ids, "churned": customers[data.TARGET]})
    outcomes.to_csv(folder / "outcomes.csv", index=False)
    print(f"wrote {len(customers)} simulated predictions and outcomes to {folder}/")
