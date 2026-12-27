"""Make a run's model the champion: uv run scripts/promote.py RUN_ID

To roll back, promote the earlier run again.
"""

import argparse

from mlflow.tracking import MlflowClient

from telco_churn.tracking import PromotionError, champion_version, promote

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run_id")
parser.add_argument(
    "--allow-worse", action="store_true", help="promote even if it scores worse than the champion"
)

if __name__ == "__main__":
    args = parser.parse_args()
    run_id = args.run_id
    before = champion_version()
    try:
        version = promote(run_id, args.allow_worse)
    except PromotionError as error:
        raise SystemExit(f"not promoted: {error}") from error

    client = MlflowClient()
    new = client.get_run(run_id).data
    old = client.get_run(before.run_id).data.metrics if before else {}
    print(f"champion: version {before.version if before else 'none'} -> {version}")
    for name in ("cv_roc_auc", "cv_log_loss"):
        was = f"{old[name]:.4f}" if name in old else "-"
        print(f"{name:12s} {was} -> {new.metrics[name]:.4f}")
    if new.tags["uncommitted_changes"] == "True":
        print("warning: trained with uncommitted changes, so its commit does not reproduce it")
