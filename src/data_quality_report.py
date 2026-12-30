import pandas as pd
import numpy as np


def generate_quality_report(
    df,
    date_col,
    target_col,
    frequency,
    missing_dates,
    missing_strategy=None,
    outlier_strategy=None,
    forecasting_ready=None,
    group_cols=None
):

    print("\n================================")
    print("       DATA QUALITY REPORT")
    print("================================")

    # 1. Dataset Information
    print("\n1. Dataset Information")
    print("Total Records:", len(df))
    print("Total Columns:", len(df.columns))

    # 2. Column Information
    print("\n2. Column Information")
    print("Date Column:", date_col)
    print("Target Column:", target_col)

    if group_cols:
        print("Grouping Columns:", group_cols)
        print("Number of Groups:", df[group_cols].drop_duplicates().shape[0])

        print("\nRecords per Group:")
        print(df.groupby(group_cols, dropna=False).size())

    # 3. Missing Values
    print("\n3. Missing Values")
    print(df.isnull().sum())
    remaining_missing = int(df.isnull().sum().sum())
    print("Remaining Missing Values:", remaining_missing)

    # 4. Duplicate Records
    print("\n4. Duplicate Records")
    duplicate_records = int(df.reset_index().duplicated().sum())
    print("Remaining Duplicate Records:", duplicate_records)

    # 5. Duplicate Dates
    print("\n5. Duplicate Dates")

    if group_cols:
        duplicate_keys = [date_col] + group_cols
        duplicate_dates = int(
            df.reset_index().duplicated(subset=duplicate_keys).sum()
        )

        repeated_timestamps = int(
            df.index.duplicated().sum()
        )

        print("Repeated Timestamps Across Groups:", repeated_timestamps)
        print("Duplicate Date-Group Combinations:", duplicate_dates)
    else:
        duplicate_dates = int(df.index.duplicated().sum())
        print("Remaining Duplicate Dates:", duplicate_dates)

    # 6. Frequency
    print("\n6. Frequency Information")
    print("Detected Frequency:", frequency)

    # 7. Missing Time Periods
    print("\n7. Missing Time Periods")
    print("Missing Periods Detected:", len(missing_dates))

    if len(missing_dates) > 0:
        print("Missing Dates Handled:", list(missing_dates))
    else:
        print("No missing periods detected.")

    # 8. Cleaning Strategies
    print("\n8. Cleaning Strategies")
    print("Missing Value Strategy:", missing_strategy)
    print("Outlier Strategy:", outlier_strategy)

    # 9. Dataset Quality Status
    issues = []

    if df.empty:
        issues.append("Dataset is empty")

        # Support single and multiple target columns
    if isinstance(target_col, str):
        target_cols = [
            col.strip() for col in target_col.split(",")
        ]
    else:
        target_cols = list(target_col)

    for column in target_cols:

        if column not in df.columns:
            issues.append(f"Target column not found: {column}")
            continue

        if df[column].isnull().any():
            issues.append(f"Missing target values: {column}")

        if not pd.api.types.is_numeric_dtype(df[column]):
            issues.append(f"Target column is not numeric: {column}")

        if not np.isfinite(df[column]).all():
            issues.append(f"Target contains infinite values: {column}")

    if group_cols:
        if duplicate_dates > 0:
            issues.append("Duplicate date-group combinations remain")
    elif df.index.duplicated().any():
        issues.append("Duplicate timestamps remain")

    if frequency is None:
        issues.append("Frequency could not be detected")

    print("\n9. Dataset Quality Status")

    if issues:
        print("Status: NEEDS ATTENTION")
        for issue in issues:
            print("-", issue)
    else:
        print("Status: ALL BASIC QUALITY CHECKS PASSED")

    # 10. Forecasting Readiness
    print("\n10. Forecasting Readiness")

    if forecasting_ready is not None:
        print("Forecasting Ready:", forecasting_ready)
    else:
        print("Forecasting Ready: Not evaluated")

    print("\n================================")

    return issues
