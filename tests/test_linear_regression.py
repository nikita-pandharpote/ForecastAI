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
    predict_linear_regression,
    evaluate_linear_regression
)

# Step 1: Load cleaned dataset
df = pd.read_csv(
    "Data/Processed/cleaned_store1_item1.csv",
    index_col="date",
    parse_dates=True
)

# Step 2: Create features
series = df["sales"]

feature_df = create_features(series)

print("\nFeature Dataset:")
print(feature_df.head())

print("\nTotal Records:", len(feature_df))

# Step 3: Split data
X_train, X_test, y_train, y_test = prepare_ml_data(
    feature_df
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Step 4: Train model
model = train_linear_regression(
    X_train,
    y_train
)

# Step 5: Predict
predictions = predict_linear_regression(
    model,
    X_test
)

# Step 6: Compare actual vs predicted
comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions
})

print("\nActual vs Predicted Sales:")
print(comparison.head(10))

# Step 7: Evaluate
metrics = evaluate_linear_regression(
    y_test,
    predictions
)

print("\nLINEAR REGRESSION EVALUATION")
print("============================")

for metric, value in metrics.items():
    print(f"{metric}: {value:.2f}")
