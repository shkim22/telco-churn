"""Score a CSV of customers: uv run scripts/predict.py INPUT.csv"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from telco_churn.policy import Policy
from telco_churn.predict import load_model, score

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path)
parser.add_argument("--output", type=Path, default=Path("data/04_predictions/predictions.csv"))
parser.add_argument("--model", type=Path, default=Path("models/model.joblib"))
parser.add_argument("--policy", type=Path, default=Path("config/policy.yaml"))

if __name__ == "__main__":
    args = parser.parse_args()
    policy = Policy(**yaml.safe_load(args.policy.read_text()))
    result = score(load_model(args.model), pd.read_csv(args.input), policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"scored {len(result)}, contact {result['contact'].sum()}, wrote {args.output}")
