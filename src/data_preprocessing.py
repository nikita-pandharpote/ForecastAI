
"""Basic preprocessing for forecasting datasets."""

import pandas as pd


def parse_date_column(date_series):
    """
    Parse common date formats automatically.
    Supports day-first and month-first formats.
    """

    date_values = date_series.astype("string").str.strip()

    # Try common unambiguous formats first
    formats = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%m-%d-%Y",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%Y-%m",
        "%Y/%m",
    ]

    parsed_dates = pd.Series(
        pd.NaT,
        index=date_series.index,
        dtype="datetime64[ns]"
    )

    for date_format in formats:
        remaining = parsed_dates.isna()

        if not remaining.any():
            break

        parsed_dates.loc[remaining] = pd.to_datetime(
            date_values.loc[remaining],
            format=date_format,
            errors="coerce"
        )

    # Final fallback for other recognizable formats
    remaining = parsed_dates.isna()

    if remaining.any():
        parsed_dates.loc[remaining] = pd.to_datetime(
            date_values.loc[remaining],
            format="mixed",
            dayfirst=True,
            errors="coerce"
        )

    return parsed_dates



def preprocess_data(df, date_col, target_col=None, target_cols=None):

    # Step 1: Validate date column
    if date_col not in df.columns:
        raise KeyError(f"Date column {date_col} not found.")

    # Step 2: Normalize target columns
    if target_cols is None:
        if target_col is None:
            raise ValueError("Provide target_col or target_cols.")
        target_cols = [target_col]

    elif isinstance(target_cols, str):
        target_cols = [target_cols]

    # Backward compatibility
    if target_col is not None and target_col not in target_cols:
        target_cols.append(target_col)

    # Step 3: Validate target columns
    missing_cols = [col for col in target_cols if col not in df.columns]

    if missing_cols:
        raise KeyError(f"Target columns not found: {missing_cols}")

    cleaned = df.copy()

    # Step 4: Parse date column
    cleaned[date_col] = parse_date_column(cleaned[date_col])

    # Step 5: Convert all target columns to numeric
    for column in target_cols:
        cleaned[column] = pd.to_numeric(
            cleaned[column],
            errors="coerce"
        )

    # Step 6: Identify invalid dates
    invalid_dates = cleaned[date_col].isna().sum()

    print("\n--- Basic Preprocessing ---")
    print("Invalid Dates:", invalid_dates)
    print("Target Columns:", target_cols)

    cleaned = cleaned.dropna(subset=[date_col])

    # Step 7: Sort dates
    cleaned = cleaned.sort_values(date_col)

    # Step 8: Set date as index
    cleaned = cleaned.set_index(date_col)

    print("Preprocessing Completed!")
    print("Index Type:", type(cleaned.index))
    print("Final Shape:", cleaned.shape)

    return cleaned
