
import pandas as pd
import numpy as np

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.model_selection import TimeSeriesSplit
import warnings


def prepare_holt_winters_data(df, target_col):

    # Select target column
    series = df[target_col].copy()

    # Convert target to numeric
    series = pd.to_numeric(series, errors="coerce")

    # Remove missing values
    series = series.dropna()

    # Sort by date
    series = series.sort_index()

    return series


def split_holt_winters_data(series, train_ratio=0.80):

    split_index = int(len(series) * train_ratio)

    train = series.iloc[:split_index]
    test = series.iloc[split_index:]

    return train, test


def train_holt_winters_model(train, seasonal_periods=12):

    model = ExponentialSmoothing(
        train,
        trend="add",
        seasonal="add",
        seasonal_periods=seasonal_periods,
        initialization_method="estimated"
    )

    fitted_model = model.fit(optimized=True)

    print("\nHolt-Winters Model Training Completed!")

    return fitted_model


def tune_holt_winters_model(train):

    print("\nStarting Holt-Winters Hyperparameter Tuning...")

    trends = ["add", "mul"]
    seasonals = ["add", "mul"]
    seasonal_periods_list = [6, 12]

    time_split = TimeSeriesSplit(n_splits=3)

    best_score = float("inf")
    best_params = None

    for trend in trends:
        for seasonal in seasonals:
            for period in seasonal_periods_list:

                fold_errors = []

                for train_index, val_index in time_split.split(train):

                    fold_train = train.iloc[train_index]
                    fold_val = train.iloc[val_index]

                    # Multiplicative models require positive data
                    if (
                        trend == "mul"
                        or seasonal == "mul"
                    ) and (fold_train <= 0).any():
                        continue

                    # Seasonal models need enough observations
                    if len(fold_train) < 2 * period:
                        continue

                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")

                            model = ExponentialSmoothing(
                                fold_train,
                                trend=trend,
                                seasonal=seasonal,
                                seasonal_periods=period,
                                initialization_method="estimated"
                            )

                            fitted_model = model.fit(
                                optimized=True
                            )

                            predictions = fitted_model.forecast(
                                len(fold_val)
                            )

                        mae = np.mean(
                            np.abs(
                                fold_val.values -
                                np.asarray(predictions)
                            )
                        )

                        fold_errors.append(mae)

                    except Exception:
                        continue

                if fold_errors:

                    avg_mae = np.mean(fold_errors)

                    print(
                        f"Trend={trend}, "
                        f"Seasonal={seasonal}, "
                        f"Period={period} | "
                        f"CV MAE: {avg_mae:.2f}"
                    )

                    if avg_mae < best_score:
                        best_score = avg_mae

                        best_params = {
                            "trend": trend,
                            "seasonal": seasonal,
                            "seasonal_periods": period
                        }

    if best_params is None:
        raise ValueError(
            "No valid Holt-Winters configuration found."
        )

    print("\nHolt-Winters Tuning Completed!")
    print("Best Parameters:", best_params)
    print("Best CV MAE:", best_score)

    return best_params, best_score



def forecast_holt_winters(model, periods):

    predictions = model.forecast(periods)

    return predictions


def evaluate_holt_winters(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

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

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }

    print("\nHolt-Winters Model Evaluation")
    print("-----------------------------")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

    return metrics
