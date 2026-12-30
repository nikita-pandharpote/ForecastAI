
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.linear_regression_model import (
    create_features,
    prepare_ml_data,
    train_linear_regression,
    tune_linear_regression,
    predict_linear_regression,
    evaluate_linear_regression
)


# Step 1: Load dataset
file_path = (
    PROJECT_ROOT
    / "Data"
    / "Processed"
    / "cleaned_store1_item1.csv"
)

df = pd.read_csv(file_path, index_col="date", parse_dates=True)

series = df["sales"]


# Step 2: Create features and split data
feature_df = create_features(series)

X_train, X_test, y_train, y_test = prepare_ml_data(feature_df)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# Step 3: Baseline Linear Regression
print("\nTraining Baseline Linear Regression...")

baseline_model = train_linear_regression(X_train, y_train)

baseline_predictions = predict_linear_regression(
    baseline_model, X_test
)

baseline_metrics = evaluate_linear_regression(
    y_test, baseline_predictions
)

print("\nBASELINE LINEAR REGRESSION RESULTS")
print(baseline_metrics)


# Step 4: Tune Ridge and Lasso
tuned_model, best_model_name, best_params = tune_linear_regression(
    X_train, y_train
)

tuned_predictions = predict_linear_regression(
    tuned_model, X_test
)

tuned_metrics = evaluate_linear_regression(
    y_test, tuned_predictions
)

print(f"\nBEST TUNED MODEL: {best_model_name}")
print("\nTUNED MODEL RESULTS")
print(tuned_metrics)


# Step 5: Compare results
print("\nBASELINE VS TUNED MODEL")
print("--------------------------------")

for metric in baseline_metrics:

    print(
        f"{metric}: "
        f"Baseline = {baseline_metrics[metric]:.3f}, "
        f"Tuned = {tuned_metrics[metric]:.3f}"
    )
