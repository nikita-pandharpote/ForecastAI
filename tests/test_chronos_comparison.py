import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.model_comparison import run_model_comparison


# Generate sample monthly sales data
df = pd.DataFrame({
    "Date": pd.date_range(
        start="2022-01-01",
        periods=60,
        freq="MS"
    ),
    "Sales": [
        100, 105, 110, 108, 115,
        120, 125, 123, 130, 135,
        140, 138, 145, 150, 155,
        160, 158, 165, 170, 175,
        180, 178, 185, 190, 195,
        200, 198, 205, 210, 215,
        220, 218, 225, 230, 235,
        240, 238, 245, 250, 255,
        260, 258, 265, 270, 275,
        280, 278, 285, 290, 295,
        300, 298, 305, 310, 315,
        320, 318, 325, 330, 335
    ]
})


comparison_df, best_model, trained_models = run_model_comparison(
    df,
    date_col="Date",
    target_col="Sales"
)

print("\nFinal Comparison:")
print(comparison_df)

print("\nBest Model:", best_model)