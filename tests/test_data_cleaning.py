
import pandas as pd

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import preprocess_data
from src.Duplicate_handler import handle_duplicates
from src.missing_value_handler import handle_missing_values
from src.missing_period_handler import handle_missing_periods
from src.outlier_handler import handle_outliers
from src.data_validation import validate_cleaned_data
from src.frequency_detection import detect_frequency




def run_cleaning_pipeline(
    missing_strategy="interpolate",
    outlier_strategy="keep"
):

    # Step 1: Load original dataset
    df = pd.read_csv("data/raw/messy_sales.csv")

    print("\n================================")
    print("Missing Strategy:", missing_strategy)
    print("Outlier Strategy:", outlier_strategy)
    print("================================")

    # Step 2: Basic preprocessing
    df = preprocess_data(df, "Date", "Sales")

    # Step 3: Handle duplicate records
    df = handle_duplicates(df)

    # Step 4: Detect frequency
    frequency = detect_frequency(df)

    if frequency is None:
        raise ValueError("Unable to detect dataset frequency.")

    # Step 5: Insert missing time periods
    df, missing_dates = handle_missing_periods(
        df,
        frequency=frequency
    )

    # Step 6: Verify inserted periods
    print("\nFrequency Detected:", frequency)
    print("\nDataset after inserting missing periods:")
    print(df)
    print("\nDataset Shape After Period Insertion:", df.shape)

    # Step 7: Handle all missing values
    df = handle_missing_values(
        df,
        strategy=missing_strategy,
        columns=["Sales"]
    )

    # Step 8: Store expected dates
    expected_index = df.index.copy()

    # Step 9: Handle outliers
    df = handle_outliers(
        df,
        strategy=outlier_strategy,
        columns=["Sales"]
    )

    # Step 10: Final data validation
    is_ready = validate_cleaned_data(
        df,
        target_column="Sales",
        expected_index=expected_index
    )

    # Step 11: Display final results
    print("\nForecasting Readiness:", is_ready)

    print("\nFinal Dataset:")
    print(df)

    print("\nFinal Shape:", df.shape)

    print("\nRemaining Missing Values:")
    print(df.isnull().sum())

    return df, is_ready
# ==========================================
# TEST 1: MISSING VALUE STRATEGIES
# ==========================================

missing_strategies = [
    "interpolate",
    "mean",
    "median",
    "ffill",
    "bfill"
]

for missing_strategy in missing_strategies:

    run_cleaning_pipeline(
        missing_strategy=missing_strategy,
        outlier_strategy="keep"
    )


# ==========================================
# TEST 2: OUTLIER HANDLING STRATEGIES
# ==========================================

outlier_strategies = [
    "keep",
    "cap",
    "interpolate",
    "remove"
]

for outlier_strategy in outlier_strategies:

    run_cleaning_pipeline(
        missing_strategy="interpolate",
        outlier_strategy=outlier_strategy
    )
print("TEST FILE STARTED")