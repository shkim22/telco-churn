"""Train and log one run to MLflow.

uv run scripts/train.py --set model.alpha=10 --note "stronger penalty"
"""

import argparse
from pathlib import Path

import yaml

from telco_churn.tracking import track


def override(config: dict, assignment: str) -> None:
    """Apply one "section.key=value" change to a setting that already exists."""
    path, separator, value = assignment.partition("=")
    section, _, key = path.partition(".")
    if not separator or key not in config.get(section, {}):
        raise SystemExit(f"--set {assignment}: expected section.key=value for an existing setting")
    config[section][key] = yaml.safe_load(value)


parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--config", type=Path, default=Path("config/train.yaml"))
parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
parser.add_argument("--note", default="", help="why you ran this; shown in MLflow")

if __name__ == "__main__":
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for assignment in args.set:
        override(config, assignment)
    run_id, result = track(config, args.note)
    for name, value in result.metrics.items():
        print(f"{name:14s} {value:.4f}")
    print(f"quality_gate   {'passed' if result.passed_gate else 'failed'}")
    print(f"run_id         {run_id}")
    if not result.passed_gate:
        raise SystemExit(1)
