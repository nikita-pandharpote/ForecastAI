
import numpy as np
import pandas as pd


# 1. Naive Forecast
def naive_forecast(series, periods=1):

    series = pd.Series(series).dropna().astype(float)

    if len(series) == 0:
        raise ValueError("At least one record is required.")

    last_value = series.iloc[-1]

    return np.repeat(last_value, periods)


# 2. Moving Average Forecast
def moving_average_forecast(series, periods=1, window=3):

    series = pd.Series(series).dropna().astype(float)

    if len(series) == 0:
        raise ValueError("At least one record is required.")

    window = min(window, len(series))

    forecast_value = series.tail(window).mean()

    return np.repeat(forecast_value, periods)


# 3. Drift Forecast
def drift_forecast(series, periods=1):

    series = pd.Series(series).dropna().astype(float)

    if len(series) < 2:
        raise ValueError("Drift requires at least 2 records.")

    first_value = series.iloc[0]
    last_value = series.iloc[-1]

    average_change = (last_value - first_value) / (len(series) - 1)

    forecasts = [
        last_value + average_change * step
        for step in range(1, periods + 1)
    ]

    return np.array(forecasts)


# 4. Simple Exponential Smoothing
def simple_exponential_smoothing_forecast(
    series,
    periods=1,
    alpha=0.3
):

    series = pd.Series(series).dropna().astype(float)

    if len(series) == 0:
        raise ValueError("At least one record is required.")

    if not 0 < alpha <= 1:
        raise ValueError("Alpha must be greater than 0 and at most 1.")

    forecast_value = series.iloc[0]

    for value in series.iloc[1:]:
        forecast_value = (
            alpha * value +
            (1 - alpha) * forecast_value
        )

    return np.repeat(forecast_value, periods)
