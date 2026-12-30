import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import pandas as pd

from src.chronos_model import chronos_forecast


# Sample historical sales data
sales = pd.Series([
    100, 105, 110, 108, 115,
    120, 125, 123, 130, 135,
    140, 138, 145, 150, 155,
    160, 158, 165, 170, 175
])

forecast = chronos_forecast(
    sales,
    forecast_horizon=5
)

print("\nChronos-3 Forecast:")
print(forecast)

print("\nForecast Length:", len(forecast))
