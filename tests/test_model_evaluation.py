
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_evaluation import (
    calculate_metrics,
    compare_models
)


# Step 1: Sample actual and predicted values

actual = [100, 200, 300, 400, 500]

predicted_arima = [110, 190, 310, 390, 510]
predicted_prophet = [120, 180, 320, 380, 520]
predicted_holt = [105, 195, 305, 395, 505]


# Step 2: Calculate metrics for each model

model_results = {

    "ARIMA": calculate_metrics(
        actual,
        predicted_arima
    ),

    "Prophet": calculate_metrics(
        actual,
        predicted_prophet
    ),

    "Holt-Winters": calculate_metrics(
        actual,
        predicted_holt
    )
}


# Step 3: Compare models

comparison_df, best_model = compare_models(model_results)


# Step 4: Display best model

print("\nSelected Model:", best_model)
