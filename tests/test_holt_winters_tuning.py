
from pathlib import Path
import sys
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.holt_winters_model import (
    prepare_holt_winters_data,
    split_holt_winters_data,
    train_holt_winters_model,
    forecast_holt_winters,
    evaluate_holt_winters,
    tune_holt_winters_model
)

# Load dataset
file_path = (
    PROJECT_ROOT / "Data" / "Processed" /
    "cleaned_retail_revenue.csv"
)

df = pd.read_csv(
    file_path,
    index_col="Date",
    parse_dates=True
)

# Prepare data
series = prepare_holt_winters_data(df, "Revenue")

train, test = split_holt_winters_data(series)

print("\nTraining Records:", len(train))
print("Testing Records:", len(test))

# 1. Baseline model
print("\nTraining Baseline Holt-Winters...")

baseline_model = train_holt_winters_model(
    train,
    seasonal_periods=12
)

baseline_predictions = forecast_holt_winters(
    baseline_model,
    len(test)
)

baseline_predictions.index = test.index

baseline_metrics = evaluate_holt_winters(
    test,
    baseline_predictions
)

# 2. Hyperparameter tuning
best_params, best_cv_mae = tune_holt_winters_model(train)

# 3. Train tuned model
print("\nTraining Tuned Holt-Winters Model...")

tuned_model = ExponentialSmoothing(
    train,
    trend=best_params["trend"],
    seasonal=best_params["seasonal"],
    seasonal_periods=best_params["seasonal_periods"],
    initialization_method="estimated"
).fit(optimized=True)

tuned_predictions = tuned_model.forecast(len(test))
tuned_predictions.index = test.index

tuned_metrics = evaluate_holt_winters(
    test,
    tuned_predictions
)

# 4. Compare
print("\nBASELINE VS TUNED HOLT-WINTERS")

comparison = pd.DataFrame(
    [baseline_metrics, tuned_metrics],
    index=["Baseline", "Tuned"]
)

print(comparison)

print("\nBest Parameters:", best_params)
print("Best CV MAE:", best_cv_mae)

if tuned_metrics["MAE"] < baseline_metrics["MAE"]:
    print("\nTuned Holt-Winters performed better!")
else:
    print("\nBaseline Holt-Winters performed better.")
