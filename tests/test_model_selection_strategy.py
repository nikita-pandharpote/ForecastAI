from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model_selection_strategy import select_eligible_models

for size in [5, 15, 50, 200]:
    try:
        models = select_eligible_models(size)
        print(f"\nDataset Records: {size}")
        print("Eligible Models:", models)
    except ValueError as error:
        print(f"\nDataset Records: {size}")
        print("Message:", error)