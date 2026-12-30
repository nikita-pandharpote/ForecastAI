
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.arima_model import (
    prepare_arima_data,
    split_arima_data,
    train_arima_model,
    tune_arima_model,
    predict_arima,
    evaluate_arima
)

# Load cleaned dataset
file_path = (
    PROJECT_ROOT / "Data" / "Processed" /
    "cleaned_store1_item1.csv"
)

df = pd.read_csv(file_path, index_col="date", parse_dates=True)

series = prepare_arima_data(df, "sales")
train, test = split_arima_data(series)

print("\nTraining Records:", len(train))
print("Testing Records:", len(test))

# 1. Original ARIMA model
print("\nTraining Original ARIMA(1,1,1)...")

baseline_model = train_arima_model(train, order=(1, 1, 1))
baseline_predictions = predict_arima(baseline_model, test)
baseline_metrics = evaluate_arima(test, baseline_predictions)

print("\nBASELINE ARIMA RESULTS")
print(baseline_metrics)

# 2. Tune ARIMA using training data only
print("\nTuning ARIMA model...")

best_order, cv_mae = tune_arima_model(train)

print("\nBest ARIMA Order:", best_order)
print("Best CV MAE:", cv_mae)

# 3. Train tuned ARIMA model
print("\nTraining Tuned ARIMA Model...")

tuned_model = train_arima_model(train, order=best_order)
tuned_predictions = predict_arima(tuned_model, test)
tuned_metrics = evaluate_arima(test, tuned_predictions)

print("\nTUNED ARIMA RESULTS")
print(tuned_metrics)

# 4. Compare results
print("\nBASELINE VS TUNED")

comparison = pd.DataFrame(
    [baseline_metrics, tuned_metrics],
    index=["Baseline ARIMA", "Tuned ARIMA"]
)

print(comparison)

if tuned_metrics["MAE"] < baseline_metrics["MAE"]:
    print("\nTuned ARIMA performed better based on MAE.")
else:
    print("\nBaseline ARIMA performed better or tuning showed no improvement.")
