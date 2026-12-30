
import pandas as pd

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.simple_forecasting_models import (
    naive_forecast,
    moving_average_forecast,
    drift_forecast,
    simple_exponential_smoothing_forecast
)

sales = pd.Series([100, 120, 110, 130, 140])

periods = 3

print("Naive:", naive_forecast(sales, periods))

print("Moving Average:",
      moving_average_forecast(sales, periods, window=3))

print("Drift:", drift_forecast(sales, periods))

print("Simple Exponential Smoothing:",
      simple_exponential_smoothing_forecast(sales, periods, alpha=0.3))
