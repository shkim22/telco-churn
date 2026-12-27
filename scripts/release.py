"""Ship the current champion: uv run scripts/release.py

Exports the champion and publishes it as a GitHub release. GitHub then checks it,
builds the image and moves the :champion image tag.
"""

import argparse
from pathlib import Path

from telco_churn.release import ReleaseError, release
from telco_churn.tracking import PromotionError, export_champion

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)

if __name__ == "__main__":
    parser.parse_args()
    try:
        export_champion(Path("models"))
        tag, new = release("models")
    except (PromotionError, ReleaseError) as error:
        raise SystemExit(f"not released: {error}") from error
    print(f"{'released' if new else 'redeploying'} {tag}")
    print("follow it with: gh run watch")
