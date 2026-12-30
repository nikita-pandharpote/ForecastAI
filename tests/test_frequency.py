import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.frequency_detection import detect_frequency


# Test different time-series frequencies
test_cases = {
    "Daily": pd.date_range(
        start="2024-01-01", periods=10, freq="D"
    ),
    "Weekly": pd.date_range(
        start="2024-01-07", periods=10, freq="W"
    ),
    "Monthly": pd.date_range(
        start="2024-01-01", periods=12, freq="MS"
    ),
    "Quarterly": pd.date_range(
        start="2022-01-01", periods=8, freq="QS"
    ),
    "Yearly": pd.date_range(
        start="2015-01-01", periods=8, freq="YS"
    )
}


for name, dates in test_cases.items():

    print(f"\n========== {name} Dataset ==========")

    df = pd.DataFrame(
        {"Sales": range(1, len(dates) + 1)},
        index=dates
    )

    frequency = detect_frequency(df)

    print("Expected:", name)
    print("Detected:", frequency)

print("\n========== Irregular Dataset ==========")

irregular_dates = pd.to_datetime([
    "2024-01-01",
    "2024-01-02",
    "2024-01-05",
    "2024-01-10",
    "2024-01-20"
])

df = pd.DataFrame(
    {"Sales": [100, 150, 200, 250, 300]},
    index=irregular_dates
)

frequency = detect_frequency(df)

print("Detected:", frequency)

print("\n========== Date Interval Analysis ==========")

date_gaps = irregular_dates.to_series().diff().dropna()

print("Date gaps:")
print(date_gaps)

print("\nUnique gaps:")
print(date_gaps.unique())
print("TEST FILE EXECUTION REACHED END")

print("\n========== Monthly Dataset with Missing Month ==========")

missing_month_dates = pd.to_datetime([
    "2024-01-01",
    "2024-02-01",
    "2024-03-01",
    "2024-05-01",
    "2024-06-01",
    "2024-07-01"
])

df = pd.DataFrame(
    {"Sales": [100, 120, 150, 180, 200, 220]},
    index=missing_month_dates
)

frequency = detect_frequency(df)

print("Expected: MS")
print("Detected:", frequency)

print("\n========== Weekly Dataset with Missing Week ==========")

missing_week_dates = pd.to_datetime([
    "2024-01-07",
    "2024-01-14",
    "2024-01-21",
    "2024-02-04",
    "2024-02-11",
    "2024-02-18"
])

df = pd.DataFrame(
    {"Sales": [100, 120, 150, 180, 200, 220]},
    index=missing_week_dates
)

frequency = detect_frequency(df)

print("Expected: W")
print("Detected:", frequency)

print("\n========== Actual Website Traffic Dataset ==========")

actual_df = pd.read_csv(
    "Data/Raw/3_website_traffic_weekly.csv"
)

actual_df["week_start"] = pd.to_datetime(
    actual_df["week_start"]
)

actual_df = actual_df.set_index("week_start")

frequency = detect_frequency(actual_df)

print("Expected: W-MON")
print("Detected:", frequency)

assert frequency == "W-MON"

print("\nALL FREQUENCY TESTS COMPLETED")
