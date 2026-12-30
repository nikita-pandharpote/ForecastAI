
import pandas as pd


def handle_missing_periods(df, frequency, group_cols=None):

    print("\n--- Missing Period Detection & Handling ---")

    # Step 1: Validate datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Dataset must have a DatetimeIndex.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    df = df.sort_index()

    # Step 2: Normal handling for univariate datasets
    if not group_cols:

        existing_dates = pd.DatetimeIndex(df.index)

        expected_dates = pd.date_range(
            start=existing_dates.min(),
            end=existing_dates.max(),
            freq=frequency
        )

        missing_dates = expected_dates.difference(existing_dates)

        print("Expected Records:", len(expected_dates))
        print("Actual Records:", len(existing_dates))
        print("Missing Periods:", len(missing_dates))

        if len(missing_dates) > 0:
            print("\nMissing Dates:")
            print(missing_dates)

            df = df.reindex(expected_dates)
            print("\nMissing periods inserted successfully!")
        else:
            print("\nNo Missing Time Periods Found!")

        print("\nFinal Records:", len(df))
        print("Final Shape:", df.shape)

        return df, missing_dates

    # Step 3: Validate grouping columns
    missing_cols = [
        col for col in group_cols if col not in df.columns
    ]

    if missing_cols:
        raise KeyError(f"Grouping columns not found: {missing_cols}")

    # Step 4: Generate common expected date range
    expected_dates = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=frequency
    )

    processed_groups = []
    all_missing_dates = set()
    total_missing_periods = 0

    print("\nGroup-wise Missing Period Detection")
    print("Grouping Columns:", group_cols)

    # Step 5: Process each group independently
    for group_key, group_df in df.groupby(
        group_cols,
        dropna=False,
        sort=False
    ):

        group_df = group_df.sort_index()

        existing_dates = pd.DatetimeIndex(group_df.index)

        missing_dates = expected_dates.difference(existing_dates)

        total_missing_periods += len(missing_dates)
        all_missing_dates.update(missing_dates)

        print(
            f"Group: {group_key} | "
            f"Records: {len(group_df)} | "
            f"Missing Periods: {len(missing_dates)}"
        )

        # Remove grouping columns before reindexing
        group_data = group_df.drop(columns=group_cols)

        # Insert missing dates for this group
        group_data = group_data.reindex(expected_dates)

        # Restore grouping column values
        group_values = (
            group_key if isinstance(group_key, tuple)
            else (group_key,)
        )

        for col, value in zip(group_cols, group_values):
            group_data[col] = value

        processed_groups.append(group_data)

    # Step 6: Combine all groups
    result = pd.concat(processed_groups).sort_index()

    result.index.name = df.index.name

    missing_dates = pd.DatetimeIndex(sorted(all_missing_dates))

    print("\nGroup-wise Missing Period Results")
    print("Total Groups:", len(processed_groups))
    print("Total Missing Group-Periods:", total_missing_periods)
    print("Unique Missing Dates:", len(missing_dates))

    print("\nFinal Records:", len(result))
    print("Final Shape:", result.shape)

    return result, missing_dates
