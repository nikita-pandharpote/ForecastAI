
"""Outlier detection and handling for forecasting datasets."""

import pandas as pd


def handle_outliers(
    df,
    strategy="keep",
    columns=None,
    group_cols=None
):

    print("\n--- Outlier Detection & Handling ---")

    cleaned = df.copy()

    if strategy not in ["keep", "cap", "interpolate", "remove"]:
        raise ValueError(
            "Strategy must be: keep, cap, interpolate, or remove."
        )

    if columns is None:
        columns = cleaned.select_dtypes(
            include="number"
        ).columns.tolist()

    for column in columns:
        if column not in cleaned.columns:
            raise KeyError(f"Column {column} not found.")

        # Allow decimal results from IQR capping/interpolation
        cleaned[column] = pd.to_numeric(
            cleaned[column], errors="coerce"
        ).astype("float64")

    if group_cols:
        missing_cols = [
            col for col in group_cols if col not in cleaned.columns
        ]
        if missing_cols:
            raise KeyError(
                f"Grouping columns not found: {missing_cols}"
            )

        grouped = cleaned.groupby(
            group_cols,
            dropna=False,
            sort=False
        )

        group_positions = [
            positions
            for positions in grouped.indices.values()
        ]

    else:
        group_positions = [list(range(len(cleaned)))]

    rows_to_remove = []

    for positions in group_positions:

        group_df = cleaned.iloc[positions].copy()

        if group_cols:
            group_name = tuple(
                group_df[col].iloc[0] for col in group_cols
            )
            print(f"\nProcessing Group: {group_name}")

        for column in columns:

            q1 = group_df[column].quantile(0.25)
            q3 = group_df[column].quantile(0.75)

            if pd.isna(q1) or pd.isna(q3):
                print(f"\n{column}: Insufficient valid values.")
                continue

            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outlier_mask = (
                (group_df[column] < lower_bound) |
                (group_df[column] > upper_bound)
            )

            outlier_count = int(outlier_mask.sum())

            print(f"\nColumn: {column}")
            print("Outliers Detected:", outlier_count)

            if outlier_count == 0:
                continue

            if strategy == "keep":
                print("Action: Outliers kept unchanged.")

            elif strategy == "cap":
                group_df[column] = group_df[column].clip(
                    lower=lower_bound,
                    upper=upper_bound
                )
                print("Action: Outliers capped using IQR bounds.")

            elif strategy == "interpolate":

                group_df.loc[outlier_mask, column] = float("nan")

                if isinstance(group_df.index, pd.DatetimeIndex):
                    group_df[column] = group_df[column].interpolate(
                        method="time",
                        limit_area="inside"
                    )
                else:
                    group_df[column] = group_df[column].interpolate(
                        limit_area="inside"
                    )

                print("Action: Interpolation attempted.")

            elif strategy == "remove":
                rows_to_remove.extend(
                    [positions[i] for i, flag in enumerate(outlier_mask) if flag]
                )

        # Update using original row positions, not date labels
        if strategy != "remove":
            for column in columns:
                cleaned.iloc[positions, cleaned.columns.get_loc(column)] = (
                    group_df[column].to_numpy()
                )

    if strategy == "remove" and rows_to_remove:
        cleaned = cleaned.drop(
            cleaned.index[rows_to_remove]
        )

    print("\nOutlier Handling Completed!")
    print("Selected Strategy:", strategy)

    return cleaned
