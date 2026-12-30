
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.random_forest_model import (
    create_features,
    prepare_ml_data,
    train_random_forest,
    tune_random_forest,
    predict_random_forest,
    evaluate_random_forest
)


# Load cleaned dataset
DATA_PATH = (
    PROJECT_ROOT
    / "Data"
    / "Processed"
    / "cleaned_store1_item1.csv"
)

df = pd.read_csv(
    DATA_PATH,
    index_col="date",
    parse_dates=True
)

series = df["sales"]

# Create features
feature_df = create_features(series)

# Split data
X_train, X_test, y_train, y_test = prepare_ml_data(
    feature_df
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# Train baseline model
print("\nTraining Baseline Random Forest...")

baseline_model = train_random_forest(
    X_train,
    y_train
)

baseline_predictions = predict_random_forest(
    baseline_model,
    X_test
)

baseline_metrics = evaluate_random_forest(
    y_test,
    baseline_predictions
)

print("\nBASELINE RANDOM FOREST RESULTS")
print(baseline_metrics)


# Tune model
tuned_model, best_params = tune_random_forest(
    X_train,
    y_train
)

# Evaluate tuned model on the same test data
tuned_predictions = predict_random_forest(
    tuned_model,
    X_test
)

tuned_metrics = evaluate_random_forest(
    y_test,
    tuned_predictions
)

print("\nTUNED RANDOM FOREST RESULTS")
print(tuned_metrics)


# Compare
comparison = pd.DataFrame(
    {
        "Baseline": baseline_metrics,
        "Tuned": tuned_metrics
    }
)

print("\nBASELINE VS TUNED COMPARISON")
print(comparison.round(3))
