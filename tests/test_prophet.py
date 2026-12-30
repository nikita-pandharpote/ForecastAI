
from pathlib import Path
import sys

import pandas as pd

# Running this file directly sets sys.path[0] to tests/, not the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prophet_model import (
    prepare_prophet_data,
    train_prophet_model,
    forecast_prophet,
    evaluate_prophet
)


# Step 1: Load dataset
df = pd.read_csv(
    PROJECT_ROOT / "Data" / "Processed" / "cleaned_retail_revenue.csv"
)

DATE_COL = "Date"
TARGET_COL = "Revenue"


# Step 2: Prepare data
prophet_df = prepare_prophet_data(
    df,
    DATE_COL,
    TARGET_COL
)

print("\nPrepared Prophet Data:")
print(prophet_df.head())

print("\nTotal Records:", len(prophet_df))
print("Missing Values:", prophet_df.isnull().sum().sum())


# Step 3: Train-test split
split_index = int(len(prophet_df) * 0.80)

train_data = prophet_df.iloc[:split_index].copy()
test_data = prophet_df.iloc[split_index:].copy()

print("\nTraining Records:", len(train_data))
print("Testing Records:", len(test_data))


# Step 4: Train Prophet
model = train_prophet_model(train_data)


# Step 5: Forecast
predictions = forecast_prophet(
    model,
    periods=len(test_data),
    freq="MS"
)


# Step 6: Actual vs Predicted
actual = test_data.set_index("ds")["y"]

results = pd.DataFrame({
    "Actual": actual,
    "Predicted": predictions["Predicted"]
})

print("\nActual vs Predicted Revenue:")
print(results)


# Step 7: Evaluate
evaluate_prophet(
    results["Actual"],
    results["Predicted"]
)
