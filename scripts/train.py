"""Train the churn model: uv run scripts/train.py"""

import argparse
from pathlib import Path

import yaml

from telco_churn.train import run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", type=Path, default=Path("config/train.yaml"))

if __name__ == "__main__":
    args = parser.parse_args()
    metadata = run(yaml.safe_load(args.config.read_text()))
    for name, value in metadata["metrics"].items():
        print(f"{name:15s} {value:.3f}")
    print(f"saved to {metadata['config']['output_dir']}/")
