
from pathlib import Path
import sys
import pandas as pd

# Step 1: Fix Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Step 2: Import ARIMA functions
from src.arima_model import (
    prepare_arima_data,
    split_arima_data,
    train_arima_model,
    predict_arima,
    evaluate_arima
)

# Step 3: Load cleaned retail revenue dataset
file_path = (
    PROJECT_ROOT / "Data" / "Processed" /
    "cleaned_retail_revenue.csv"
)

df = pd.read_csv(
    file_path,
    index_col="Date",
    parse_dates=True
)

print("=" * 50)
print("             ARIMA MODEL TEST")
print("=" * 50)

# Step 4: Prepare ARIMA data
series = prepare_arima_data(df, "Revenue")

print("\nPrepared ARIMA Data:")
print(series.head())

print("\nTotal Records:", len(series))
print("Missing Values:", series.isnull().sum())
print("Index Type:", type(series.index))

# Step 5: Split data chronologically
train, test = split_arima_data(series)

print("\nTraining Records:", len(train))
print("Testing Records:", len(test))

print("\nTraining Date Range:")
print(train.index.min(), "to", train.index.max())

print("\nTesting Date Range:")
print(test.index.min(), "to", test.index.max())

# Step 6: Train tuned ARIMA model
# Default order should now be (3, 0, 0)
model = train_arima_model(train)

print("\nSelected ARIMA Order:", model.model.order)

print("\nARIMA Model Summary:")
print(model.summary())

# Step 7: Generate predictions
predictions = predict_arima(model, test)

print("\nActual vs Predicted Revenue:")

comparison = pd.DataFrame({
    "Actual": test,
    "Predicted": predictions
})

print(comparison)

# Step 8: Evaluate model
metrics = evaluate_arima(test, predictions)

print("\nARIMA Model Evaluation:")

for metric, value in metrics.items():
    print(f"{metric}: {value:.2f}")

print("\nARIMA MODEL TEST COMPLETED!")
