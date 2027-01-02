
import os

import numpy as np
import pandas as pd
from src.simple_forecasting_models import (
    naive_forecast,
    moving_average_forecast,
    drift_forecast,
    simple_exponential_smoothing_forecast
)

from src.arima_model import (
    prepare_arima_data,
    train_arima_model
)

from src.prophet_model import (
    prepare_prophet_data,
    train_prophet_model,
    forecast_prophet
)

from src.holt_winters_model import (
    prepare_holt_winters_data,
    train_holt_winters_model,
    forecast_holt_winters
)

from src.linear_regression_model import (
    create_features,
    train_linear_regression,
    predict_linear_regression
)

from src.random_forest_model import (
    train_random_forest,
    predict_random_forest
)

from src.decision_tree_model import (
    train_decision_tree,
    predict_decision_tree
)


# ==========================================
# FREQUENCY DETECTION
# ==========================================

def get_forecasting_frequency(index):

    frequency = pd.infer_freq(index)

    if frequency is None:
        raise ValueError("Could not determine dataset frequency.")

    return frequency


def get_seasonal_periods(frequency):

    if frequency.startswith(("D", "B")):
        return 7

    if frequency.startswith("W"):
        return 52

    if frequency.startswith(("M", "ME")):
        return 12

    if frequency.startswith(("Q", "QE")):
        return 4

    raise ValueError(
        f"Unsupported seasonal frequency: {frequency}"
    )


# ==========================================
# RECURSIVE ML FORECASTING
# ==========================================

def recursive_ml_forecast(model, history, periods, predict_function):

    history = list(history)
    predictions = []

    for _ in range(periods):

        if len(history) < 30:
            raise ValueError(
                "At least 30 historical observations are required."
            )

        features = pd.DataFrame([{
            "lag_1": history[-1],
            "lag_7": history[-7],
            "lag_14": history[-14],
            "lag_30": history[-30],
            "rolling_mean_7": np.mean(history[-7:]),
            "rolling_mean_30": np.mean(history[-30:])
        }])

        prediction = predict_function(model, features)

        prediction = float(
            np.asarray(prediction).reshape(-1)[0]
        )

        # Debugging: inspect future features and prediction
        print("\nFuture Features:")
        print(features)
        print("Prediction:", prediction)

        predictions.append(prediction)
        history.append(prediction)

    return predictions


# ==========================================
# MAIN FUTURE FORECASTING PIPELINE
# ==========================================

def run_forecasting_pipeline(
    df,
    target_col,
    selected_model,
    date_col="date",
    periods=12,
    frequency=None
):

    print("\n===================================")
    print(" FUTURE FORECASTING PIPELINE")
    print("===================================")

    if periods <= 0:
        raise ValueError("Forecast periods must be greater than zero.")

    df = df.copy()

    # Prepare datetime index
    if date_col in df.columns:

        df[date_col] = pd.to_datetime(
            df[date_col],
            errors="coerce"
        )

        df = df.dropna(subset=[date_col])
        df = df.set_index(date_col)

    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found."
        )

    series = pd.to_numeric(
        df[target_col],
        errors="coerce"
    ).dropna()

    if len(series) < 5:
        raise ValueError(
        "At least 5 records are required for forecasting."
    )

    if not series.index.is_unique:
        raise ValueError("Duplicate dates found.")

    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("Target contains infinite values.")

    # Detect frequency automatically
    if frequency is None:
        frequency = get_forecasting_frequency(series.index)

    seasonal_periods = get_seasonal_periods(frequency)

    print("\nSelected Model:", selected_model)
    print("Total Training Records:", len(series))
    print("Detected Frequency:", frequency)
    print("Forecast Horizon:", periods)

    # Generate future dates
    forecast_dates = pd.date_range(
        start=series.index[-1],
        periods=periods + 1,
        freq=frequency
    )[1:]

    # ======================================
    # ARIMA
    # ======================================

    if selected_model == "ARIMA":

        print("\nRetraining ARIMA on complete dataset...")

        model = train_arima_model(series)

        forecast_values = model.forecast(steps=periods)

        # ======================================
    # NAIVE FORECAST
    # ======================================

    elif selected_model == "Naive":

        print("\nGenerating Naive Forecast...")

        forecast_values = naive_forecast(
            series,
            periods=periods
        )

    # ======================================
    # MOVING AVERAGE
    # ======================================

    elif selected_model == "Moving Average":

        print("\nGenerating Moving Average Forecast...")

        forecast_values = moving_average_forecast(
            series,
            periods=periods,
            window=3
        )

    # ======================================
    # DRIFT FORECAST
    # ======================================

    elif selected_model == "Drift":

        print("\nGenerating Drift Forecast...")

        forecast_values = drift_forecast(
            series,
            periods=periods
        )

    # ======================================
    # SIMPLE EXPONENTIAL SMOOTHING
    # ======================================

    elif selected_model == "Simple Exponential Smoothing":

        print("\nGenerating Simple Exponential Smoothing Forecast...")

        forecast_values = simple_exponential_smoothing_forecast(
            series,
            periods=periods,
            alpha=0.3
        )

    # ======================================
    # PROPHET
    # ======================================

    elif selected_model == "Prophet":

        print("\nRetraining Prophet on complete dataset...")

        prophet_input = (
            series.rename_axis(date_col)
            .reset_index()
        )

        prophet_df = prepare_prophet_data(
            prophet_input,
            date_col,
            target_col
        )

        model = train_prophet_model(prophet_df)

        forecast_df = forecast_prophet(
            model,
            periods=periods,
            freq=frequency
        )

        forecast_df = forecast_df.reset_index()

        print("\nForecasting Completed!")
        print("\nFuture Forecast:")
        print(forecast_df)

        return forecast_df

    # ======================================
    # HOLT-WINTERS
    # ======================================

    elif selected_model == "Holt-Winters":

        print("\nRetraining Holt-Winters on complete dataset...")

        model = train_holt_winters_model(
            series,
            seasonal_periods=seasonal_periods
        )

        forecast_values = forecast_holt_winters(
            model,
            periods=periods
        )
        
     # ======================================
    # CHRONOS-3
    # ======================================

    elif selected_model == "Chronos":

        ENABLE_CHRONOS = (
            os.getenv("FORECASTAI_ENABLE_CHRONOS", "true").lower()
            in ("true", "1", "yes")
        )

        if not ENABLE_CHRONOS:
            raise RuntimeError(
                "Chronos is disabled on this deployment. "
                "Please select another eligible forecasting model."
            )

        print("\nGenerating Chronos-3 Forecast...")

        from src.chronos_model import chronos_forecast

        forecast_values = chronos_forecast(
            series,
            forecast_horizon=periods
        )

    # ======================================
    # LINEAR REGRESSION
    # ======================================

    elif selected_model == "Linear Regression":
        print("\nRetraining Linear Regression on complete dataset...")

        feature_df = create_features(series.rename("sales"))

        X_train = feature_df.drop(columns=["sales"])
        y_train = feature_df["sales"]

        model = train_linear_regression(
            X_train,
            y_train
        )

        forecast_values = recursive_ml_forecast(
            model,
            series.to_list(),
            periods,
            predict_linear_regression
        )

    # ======================================
    # RANDOM FOREST
    # ======================================

    elif selected_model == "Random Forest":

        print("\nRetraining Random Forest on complete dataset...")

        feature_df = create_features(series.rename("sales"))

        X_train = feature_df.drop(columns=["sales"])
        y_train = feature_df["sales"]

        model = train_random_forest(
            X_train,
            y_train
        )

        forecast_values = recursive_ml_forecast(
            model,
            series.to_list(),
            periods,
            predict_random_forest
        )

    # ======================================
    # DECISION TREE
    # ======================================

    elif selected_model == "Decision Tree":

        print("\nRetraining Decision Tree on complete dataset...")

        feature_df = create_features(series.rename("sales"))

        X_train = feature_df.drop(columns=["sales"])
        y_train = feature_df["sales"]

        model = train_decision_tree(
            X_train,
            y_train
        )

        forecast_values = recursive_ml_forecast(
            model,
            series.to_list(),
            periods,
            predict_decision_tree
        )

    else:

        raise ValueError(
            f"Unsupported model: {selected_model}"
        )

    # ======================================
    # CREATE FINAL FORECAST DATAFRAME
    # ======================================

    forecast_values = np.asarray(
        forecast_values
    ).reshape(-1)

    if len(forecast_values) != periods:
        raise ValueError("Forecast length mismatch.")

    forecast_df = pd.DataFrame({
        "Date": forecast_dates,
        "Predicted": forecast_values
    })

    print("\nForecasting Completed!")
    print("\nFuture Forecast:")
    print(forecast_df)

    return forecast_df
