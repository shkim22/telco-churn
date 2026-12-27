"""Check live predictions for drift, and for accuracy once outcomes are known.

uv run scripts/monitor.py PREDICTIONS.jsonl --outcomes OUTCOMES.csv

OUTCOMES.csv has two columns: prediction_id, and churned (Yes or No).
Exits with 2 if anything needs attention, so a scheduler can alert on it.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from telco_churn.monitoring import check_drift, check_performance, load_predictions
from telco_churn.report import render

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("predictions", type=Path)
parser.add_argument("--outcomes", type=Path)
parser.add_argument("--days", type=float, help="only look at the last N days")
parser.add_argument("--metadata", type=Path, default=Path("models/metadata.json"))
parser.add_argument("--config", type=Path, default=Path("config/monitoring.yaml"))
parser.add_argument("--report", type=Path, default=Path("reports/monitoring.html"))

if __name__ == "__main__":
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text())
    config = yaml.safe_load(args.config.read_text())
    version = metadata["model_version"]
    if not metadata.get("reference"):
        raise SystemExit(f"model {version} predates monitoring: train, promote and export again")

    predictions = load_predictions(args.predictions, version, args.days)
    if predictions.empty:
        raise SystemExit(f"no predictions from model {version} in {args.predictions}")
    drift = check_drift(predictions, metadata["reference"], config)
    performance = []
    if args.outcomes:
        performance = check_performance(
            predictions,
            pd.read_csv(args.outcomes),
            config,
        )

    simulated = "simulated" in predictions and bool(predictions["simulated"].any())
    summary = f"Model {version}, {len(predictions):,} predictions"
    print(summary + (" (simulated)" if simulated else ""))
    for check in performance + [c for c in drift if c.status != "ok"]:
        value = "" if check.psi is None else f"PSI {check.psi:.3f}, "
        print(f"  {check.status:16s}{check.name}: {value}{check.detail}")
    steady = sum(c.status == "ok" for c in drift)
    print(f"  {steady} of {len(drift)} drift checks ok")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render("Churn model monitoring", summary, drift, performance, simulated))
    print(f"report: {args.report}")
    if any(c.status == "alert" for c in drift + performance):
        raise SystemExit(2)
