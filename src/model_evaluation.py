
import numpy as np


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    # Check prediction lengths
    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted values must have the same length."
        )

    if len(actual) == 0:
        raise ValueError("Cannot evaluate empty predictions.")

    # Calculate MAE
    mae = np.mean(np.abs(actual - predicted))

    # Calculate RMSE
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    # Calculate MAPE (ignore zero actual values)
    nonzero = actual != 0

    mape = (
        np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
        if np.any(nonzero)
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }

import pandas as pd


def compare_models(model_results):

    # Convert model results into DataFrame
    comparison_df = pd.DataFrame(model_results).T

    # Sort models by MAE (lowest error first)
    comparison_df = comparison_df.sort_values(
        by="MAE",
        ascending=True
    )

    # Identify best model
    best_model = comparison_df.index[0]

    print("\nMODEL PERFORMANCE COMPARISON")
    print("============================")
    print(comparison_df.round(2))

    print("\nBest Model:", best_model)

    return comparison_df, best_model
