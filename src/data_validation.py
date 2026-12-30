
import pandas as pd
import numpy as np


def validate_cleaned_data(df, target_column, expected_index=None):

    print("\n================================")
    print("FINAL DATA VALIDATION")
    print("================================")

    checks = {
        "DatetimeIndex": isinstance(df.index, pd.DatetimeIndex),

        "Sorted Dates": df.index.is_monotonic_increasing,

        "Unique Dates": not df.index.has_duplicates,

        "No Missing Target Values": not df[target_column].isnull().any(),

        "Numeric Target": pd.api.types.is_numeric_dtype(
            df[target_column]
        ),

        "No Infinite Values": np.isfinite(
            df[target_column].dropna()
        ).all()
    }

    # Check expected time periods
    if expected_index is not None:

        missing_dates = expected_index.difference(df.index)
        extra_dates = df.index.difference(expected_index)

        checks["Complete Time Frequency"] = (
            len(missing_dates) == 0 and
            len(extra_dates) == 0
        )

        if len(missing_dates) > 0:
            print("\nMissing Expected Dates:")
            print(missing_dates.tolist())

        if len(extra_dates) > 0:
            print("\nUnexpected Extra Dates:")
            print(extra_dates.tolist())

    # Display results
    for check, result in checks.items():

        status = "PASSED" if result else "FAILED"

        print(f"{check}: {status}")

    if all(checks.values()):

        print("\nDataset is READY for forecasting!")

    else:

        print("\nDataset is NOT READY for forecasting!")

    return all(checks.values())
