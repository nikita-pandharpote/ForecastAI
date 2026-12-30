import pandas as pd
from pathlib import Path
from contextlib import redirect_stdout
import io

from src.data_preprocessing import preprocess_data
from src.Duplicate_handler import handle_duplicates
from src.frequency_detection import detect_frequency
from src.missing_period_handler import handle_missing_periods
from src.missing_value_handler import handle_missing_values
from src.outlier_handler import handle_outliers
from src.data_validation import validate_cleaned_data
from src.data_quality_report import generate_quality_report


def count_remaining_outliers(df, columns, group_cols=None):
    """
    Count remaining IQR outlier values after cleaning.
    Uses the same 1.5 * IQR method as outlier_handler.py.
    Counts outlier values, not unique rows.
    """

    total_outliers = 0

    if group_cols:
        grouped = df.groupby(
            group_cols,
            dropna=False,
            sort=False
        )
        group_positions = list(grouped.indices.values())
    else:
        group_positions = [list(range(len(df)))]

    for positions in group_positions:
        group_df = df.iloc[positions]

        for column in columns:
            if column not in group_df.columns:
                continue

            values = group_df[column].dropna()

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            if pd.isna(q1) or pd.isna(q3):
                continue

            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outlier_mask = (
                (values < lower_bound) |
                (values > upper_bound)
            )

            total_outliers += int(outlier_mask.sum())

    return total_outliers


def run_cleaning_pipeline(
    df,
    date_col,
    target_col=None,
    target_cols=None,
    missing_strategy="interpolate",
    outlier_strategy="keep",
    output_path="data/processed/cleaned_sales.csv",
    group_cols=None
):

    print("\n================================")
    print("     DATA CLEANING PIPELINE")
    print("================================")

    original_records = len(df)
    original_missing_values = int(df.isnull().sum().sum())

    # Step 1: Normalize target columns
    if target_cols is None:
        if target_col is None:
            raise ValueError("Provide target_col or target_cols.")
        target_cols = [target_col]

    elif isinstance(target_cols, str):
        target_cols = [target_cols]

    else:
        target_cols = list(target_cols)

    if target_col is not None and target_col not in target_cols:
        target_cols.append(target_col)

    # Step 2: Basic preprocessing
    df = preprocess_data(
        df,
        date_col,
        target_col=target_col,
        target_cols=target_cols
    )

    # Step 3: Validate grouping columns
    if group_cols:
        missing_cols = [
            col for col in group_cols if col not in df.columns
        ]

        if missing_cols:
            raise KeyError(
                f"Grouping columns not found: {missing_cols}"
            )

    # Step 4: Duplicate detection
    duplicate_rows = int(
        df.reset_index().duplicated().sum()
    )

    if group_cols:
        duplicate_dates = int(
            df.reset_index().duplicated(
                subset=[date_col] + group_cols
            ).sum()
        )
    else:
        duplicate_dates = int(df.index.duplicated().sum())

    # Step 5: Handle duplicates
    df = handle_duplicates(
        df,
        group_cols=group_cols
    )

    # Step 6: Detect frequency
    frequencies = None

    if group_cols:
        frequencies = {}

        for group_key, group_df in df.groupby(
            group_cols,
            dropna=False,
            sort=False
        ):
            group_frequency = detect_frequency(group_df)

            if group_frequency is None:
                raise ValueError(
                    f"Unable to detect frequency for group {group_key}."
                )

            frequencies[str(group_key)] = group_frequency

        unique_frequencies = set(frequencies.values())

        if len(unique_frequencies) != 1:
            raise ValueError(
                f"Groups have different frequencies: {frequencies}"
            )

        frequency = next(iter(unique_frequencies))

        print("\nGroup Frequencies:", frequencies)

    else:
        frequency = detect_frequency(df)

        if frequency is None:
            raise ValueError(
                "Unable to detect dataset frequency."
            )

    # Step 7: Handle missing periods
    df, missing_dates = handle_missing_periods(
        df,
        frequency,
        group_cols=group_cols
    )

    # Step 8: Handle missing values
    missing_values_before = int(
        df.isnull().sum().sum()
    )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    df = handle_missing_values(
        df,
        strategy=missing_strategy,
        columns=numeric_columns,
        group_cols=group_cols
    )

    missing_values_after_imputation = int(
        df.isnull().sum().sum()
    )

    # Step 9: Store expected index
    expected_index = df.index.copy()

    # Step 10: Handle outliers
    df = handle_outliers(
        df,
        strategy=outlier_strategy,
        columns=target_cols,
        group_cols=group_cols
    )

    # Step 11: Calculate final quality metrics
    missing_values_after_cleaning = int(
        df.isnull().sum().sum()
    )

    outliers_after_cleaning = count_remaining_outliers(
        df,
        columns=target_cols,
        group_cols=group_cols
    )

    # Step 12: Validate cleaned dataset
    forecasting_ready = True

    if group_cols:
        for group_key, group_df in df.groupby(
            group_cols,
            dropna=False,
            sort=False
        ):
            for column in target_cols:
                group_ready = validate_cleaned_data(
                    group_df,
                    target_column=column,
                    expected_index=group_df.index
                )

                if not group_ready:
                    forecasting_ready = False
                    print(
                        f"Validation failed for group {group_key}, "
                        f"target {column}"
                    )

    else:
        for column in target_cols:
            target_ready = validate_cleaned_data(
                df,
                target_column=column,
                expected_index=expected_index
            )

            if not target_ready:
                forecasting_ready = False
                print("Validation failed for target:", column)

    # Step 13: Save cleaned dataset
    df.index.name = date_col

    output_file = Path(output_path)
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_file)

    print("\nCleaned dataset saved successfully!")
    print("File:", output_file)

    # Step 14: Generate quality report
    report_buffer = io.StringIO()

    with redirect_stdout(report_buffer):
        generate_quality_report(
            df=df,
            date_col=date_col,
            target_col=", ".join(target_cols),
            frequency=frequency,
            missing_dates=missing_dates,
            missing_strategy=missing_strategy,
            outlier_strategy=outlier_strategy,
            forecasting_ready=forecasting_ready,
            group_cols=group_cols
        )

    report_text = report_buffer.getvalue()

    report_path = (
        output_file.parent / "data_quality_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report_text)

    print(report_text)

    print("Quality report saved successfully!")
    print("Report:", report_path)

    # Step 15: Pipeline information
    cleaning_details = {
        "original_records": original_records,
        "final_records": len(df),

        "original_missing_values": original_missing_values,
        "missing_values_before_imputation": missing_values_before,
        "missing_values_after_imputation": missing_values_after_imputation,
        "missing_values_after_cleaning": missing_values_after_cleaning,

        "outliers_after_cleaning": outliers_after_cleaning,

        "duplicate_rows_detected": duplicate_rows,
        "duplicate_dates_detected": duplicate_dates,
        "missing_dates_detected": missing_dates,

        "frequency": frequency,
        "group_cols": group_cols,
        "group_frequencies": frequencies,

        "missing_strategy": missing_strategy,
        "outlier_strategy": outlier_strategy,

        "forecasting_ready": forecasting_ready,
        "cleaned_file": str(output_file),
        "quality_report_file": str(report_path)
    }

    print("\n================================")
    print("     CLEANING COMPLETED")
    print("================================")

    print("Forecasting Ready:", forecasting_ready)
    print("Missing Values After Cleaning:", missing_values_after_cleaning)
    print("Outliers After Cleaning:", outliers_after_cleaning)

    return df, cleaning_details
