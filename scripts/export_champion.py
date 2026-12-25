"""Write the champion model to models/ for scoring and Docker: uv run scripts/export_champion.py"""

import argparse
from pathlib import Path

from telco_churn.tracking import export_champion

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("models"))

if __name__ == "__main__":
    output = parser.parse_args().output
    metadata = export_champion(output)
    print(f"exported {metadata['model_version']} to {output}/")
