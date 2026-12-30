
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.automated_forecasting_engine import (
    prepare_forecasting_data,
    compare_forecasting_models,
    generate_future_forecast
)

# Load dataset
df = pd.read_csv(
    PROJECT_ROOT / "Data" / "Raw" / "store1_item1_sales.csv"
)

# Step 1: Clean data
cleaned_df, cleaning_details, date_col, target_col = (
    prepare_forecasting_data(
        df=df,
        output_dir=PROJECT_ROOT / "Data" / "Processed"
    )
)

# Step 2: Compare models
comparison_df, best_model, trained_models = (
    compare_forecasting_models(
        cleaned_df=cleaned_df,
        date_col=date_col,
        target_col=target_col
    )
)

# Step 3: Generate 30-day forecast
forecast_df = generate_future_forecast(
    cleaned_df=cleaned_df,
    target_col=target_col,
    date_col=date_col,
    best_model=best_model,
    periods=30,
    frequency=cleaning_details["frequency"],
    output_dir=PROJECT_ROOT / "Data" / "Processed"
)

# Step 4: Validate forecast
assert len(forecast_df) == 30
assert not forecast_df.empty
assert forecast_df["Predicted"].notna().all()

print("\nFuture Forecast Test Passed!")
print("Selected Model:", best_model)
print("Forecast Records:", len(forecast_df))
print("Forecast File:", PROJECT_ROOT / "Data" / "Processed" / "forecast_results.csv")
print(forecast_df.head())
