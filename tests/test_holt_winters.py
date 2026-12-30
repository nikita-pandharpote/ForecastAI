
from pathlib import Path
import sys
import pandas as pd

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.holt_winters_model import (
    prepare_holt_winters_data,
    split_holt_winters_data,
    train_holt_winters_model,
    forecast_holt_winters,
    evaluate_holt_winters
)


# Step 1: Load cleaned dataset
df = pd.read_csv(
    PROJECT_ROOT / "Data" / "Processed" / "cleaned_retail_revenue.csv",
    index_col="Date",
    parse_dates=True
)

TARGET_COL = "Revenue"


# Step 2: Prepare data
series = prepare_holt_winters_data(df, TARGET_COL)

print("\nPrepared Holt-Winters Data:")
print(series.head())

print("\nTotal Records:", len(series))
print("Missing Values:", series.isnull().sum())


# Step 3: Train-test split
train, test = split_holt_winters_data(series)

print("\nTraining Records:", len(train))
print("Testing Records:", len(test))

print("\nTraining Date Range:")
print(train.index.min(), "to", train.index.max())

print("\nTesting Date Range:")
print(test.index.min(), "to", test.index.max())


# Step 4: Train Holt-Winters
model = train_holt_winters_model(
    train,
    seasonal_periods=12
)


# Step 5: Forecast
predictions = forecast_holt_winters(
    model,
    periods=len(test)
)

predictions.index = test.index


# Step 6: Actual vs Predicted
results = pd.DataFrame({
    "Actual": test,
    "Predicted": predictions
})

print("\nActual vs Predicted Revenue:")
print(results)


# Step 7: Evaluate
evaluate_holt_winters(
    results["Actual"],
    results["Predicted"]
)
