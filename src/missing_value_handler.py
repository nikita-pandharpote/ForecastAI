
"""Missing value detection and handling for forecasting datasets."""

import pandas as pd


def handle_missing_values(
    df,
    strategy="interpolate",
    columns=None,
    group_cols=None
):
    print("\n--- Missing Value Handling ---")

    cleaned = df.copy()

    valid_strategies = [
        "interpolate", "mean", "median", "ffill", "bfill"
    ]

    if strategy not in valid_strategies:
        raise ValueError(
            f"Strategy must be one of: {valid_strategies}"
        )

    if columns is None:
        columns = cleaned.select_dtypes(
            include="number"
        ).columns.tolist()

    for column in columns:
        if column not in cleaned.columns:
            raise KeyError(f"Column {column} not found.")

    if group_cols:
        missing_cols = [
            col for col in group_cols
            if col not in cleaned.columns
        ]
        if missing_cols:
            raise KeyError(
                f"Grouping columns not found: {missing_cols}"
            )

    print("\nMissing Values Before Cleaning:")
    print(cleaned[columns].isna().sum())

    if group_cols:

        grouped = cleaned.groupby(
            group_cols,
            dropna=False,
            sort=False
        )

        group_positions_dict = grouped.indices

        for group_key, group_df in grouped:

            # Handle pandas single-column group key differences
            lookup_key = group_key

            if lookup_key not in group_positions_dict:
                if len(group_cols) == 1:
                    lookup_key = group_key[0]

            group_positions = group_positions_dict[lookup_key]

            # Sort group chronologically and retain matching row positions
            group_df = cleaned.iloc[group_positions].copy()

            order = group_df.index.argsort(kind="stable")

            group_df = group_df.iloc[order]
            sorted_positions = group_positions[order]

            for column in columns:

                missing_count = int(group_df[column].isna().sum())

                if missing_count == 0:
                    continue

                print(
                    f"\nGroup: {group_key} | "
                    f"Column: {column} | "
                    f"Missing: {missing_count}"
                )

                if strategy == "interpolate":

                    if isinstance(group_df.index, pd.DatetimeIndex):
                        group_df[column] = group_df[column].interpolate(
                            method="time",
                            limit_area="inside"
                        )
                    else:
                        group_df[column] = group_df[column].interpolate(
                            limit_area="inside"
                        )

                elif strategy == "mean":
                    group_df[column] = group_df[column].fillna(
                        group_df[column].mean()
                    )

                elif strategy == "median":
                    group_df[column] = group_df[column].fillna(
                        group_df[column].median()
                    )

                elif strategy == "ffill":
                    group_df[column] = group_df[column].ffill()

                elif strategy == "bfill":
                    group_df[column] = group_df[column].bfill()

            # Update only the original rows belonging to this group
            cleaned.iloc[
                sorted_positions,
                cleaned.columns.get_indexer(columns)
            ] = group_df[columns].to_numpy()

    else:

        # Original non-grouped behavior
        for column in columns:

            missing_count = int(cleaned[column].isna().sum())

            if missing_count == 0:
                print(f"\n{column}: No missing values.")
                continue

            print("\nColumn:", column)
            print("Missing Count:", missing_count)

            if strategy == "interpolate":

                if isinstance(cleaned.index, pd.DatetimeIndex):
                    cleaned[column] = cleaned[column].interpolate(
                        method="time",
                        limit_area="inside"
                    )
                else:
                    cleaned[column] = cleaned[column].interpolate(
                        limit_area="inside"
                    )

            elif strategy == "mean":
                cleaned[column] = cleaned[column].fillna(
                    cleaned[column].mean()
                )

            elif strategy == "median":
                cleaned[column] = cleaned[column].fillna(
                    cleaned[column].median()
                )

            elif strategy == "ffill":
                cleaned[column] = cleaned[column].ffill()

            elif strategy == "bfill":
                cleaned[column] = cleaned[column].bfill()

    print("\nMissing Values After Cleaning:")
    print(cleaned[columns].isna().sum())

    print("\nMissing Value Handling Completed!")
    print("Selected Strategy:", strategy)

    return cleaned
