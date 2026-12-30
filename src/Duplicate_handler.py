
import pandas as pd


def handle_duplicates(df, group_cols=None):
    """
    Remove exact duplicate records.

    If group_cols are provided, check duplicate timestamps
    within each group rather than globally.
    """

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(
            "DataFrame must have a DatetimeIndex."
        )

    data = df.reset_index()
    date_column = data.columns[0]

    original_count = len(data)

    # Validate grouping columns
    if group_cols:
        missing_cols = [
            col for col in group_cols
            if col not in data.columns
            
        ]

        if missing_cols:
            raise KeyError(
                f"Grouping columns not found: {missing_cols}"
            )

    # Remove exact duplicate records
    exact_duplicates = int(data.duplicated().sum())
    data = data.drop_duplicates()

    # Check duplicate timestamps within groups
    if group_cols:
        duplicate_keys = [date_column] + group_cols

        duplicate_count = int(
            data.duplicated(
                subset=duplicate_keys
            ).sum()
        )

        conflicting = data[
            data.duplicated(
                subset=duplicate_keys,
                keep=False
            )
        ]

        print("\nGroup-wise Duplicate Detection")
        print("-----------------------------")
        print("Grouping Columns:", group_cols)
        print("Duplicate Date-Group Records:", duplicate_count)

    else:
        duplicate_count = int(
            data[date_column].duplicated().sum()
        )

        conflicting = data[
            data[date_column].duplicated(keep=False)
        ]

    data = data.set_index(date_column)
    data.index = pd.DatetimeIndex(data.index)

    print("\nDuplicate Handling Results")
    print("--------------------------")
    print("Original Records:", original_count)
    print("Exact Duplicates Removed:", exact_duplicates)
    print("Remaining Records:", len(data))
    print("Duplicate Timestamp Records:", duplicate_count)

    if not conflicting.empty:
        print("\nDuplicate records requiring review:")
        print(conflicting.head(10))

    return data

