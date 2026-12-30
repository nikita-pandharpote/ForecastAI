
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.decision_tree_model import (
    create_features,
    prepare_ml_data,
    train_decision_tree,
    tune_decision_tree,
    predict_decision_tree,
    evaluate_decision_tree
)


# Step 1: Load cleaned dataset
file_path = PROJECT_ROOT / "Data" / "Processed" / "cleaned_store1_item1.csv"

df = pd.read_csv(file_path, index_col="date", parse_dates=True)

series = df["sales"]


# Step 2: Create features
feature_df = create_features(series)

X_train, X_test, y_train, y_test = prepare_ml_data(feature_df)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# Step 3: Train baseline Decision Tree
print("\nTraining Baseline Decision Tree...")

baseline_model = train_decision_tree(X_train, y_train)

baseline_predictions = predict_decision_tree(
    baseline_model, X_test
)

baseline_metrics = evaluate_decision_tree(
    y_test, baseline_predictions
)

print("\nBASELINE DECISION TREE RESULTS")
print(baseline_metrics)


# Step 4: Tune Decision Tree
tuned_model, best_params = tune_decision_tree(
    X_train, y_train
)

tuned_predictions = predict_decision_tree(
    tuned_model, X_test
)

tuned_metrics = evaluate_decision_tree(
    y_test, tuned_predictions
)

print("\nTUNED DECISION TREE RESULTS")
print(tuned_metrics)


# Step 5: Compare results
print("\nBASELINE VS TUNED DECISION TREE")
print("--------------------------------")

for metric in baseline_metrics:
    print(
        f"{metric}: "
        f"Baseline = {baseline_metrics[metric]:.3f}, "
        f"Tuned = {tuned_metrics[metric]:.3f}"
    )
