
from pathlib import Path
import pandas as pd

from src.column_detection import detect_dataset_columns
from src.cleaning_pipeline import run_cleaning_pipeline
from src.model_comparison import run_model_comparison
from src.forecasting_pipeline import run_forecasting_pipeline

def resolve_column_name(df, requested_col):

    normalized_columns = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    key = str(requested_col).strip().lower()

    if key not in normalized_columns:
        raise ValueError(
            f"Column '{requested_col}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    return normalized_columns[key]




def prepare_forecasting_data(
    df,
    date_col=None,
    target_col=None,
    missing_strategy="interpolate",
    outlier_strategy="keep",
    output_dir="Data/Processed"
):

    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    # Step 1: Detect dataset columns
    detection = detect_dataset_columns(df)

    date_columns = detection["date_columns"]
    target_columns = detection["target_candidates"]
    grouping_candidates = detection["grouping_candidates"]

    print("\nDetected Date Columns:", date_columns)
    print("Detected Target Columns:", target_columns)
    print("Detected Grouping Columns:", grouping_candidates)

    # Step 2: Select date column
    if date_col is None:
        if len(date_columns) == 0:
            raise ValueError("No date column detected.")

        if len(date_columns) > 1:
            raise ValueError(
                f"Multiple date columns detected: {date_columns}. "
                "Please specify date_col."
            )

        date_col = date_columns[0]

    date_col = resolve_column_name(df, date_col)

    if date_col not in date_columns:
        raise ValueError(
            f"'{date_col}' is not a valid date column."
        )

    # Step 3: Select target columns
    if target_col is None:

        if len(target_columns) == 0:
            raise ValueError("No numeric target column detected.")

        target_cols = target_columns.copy()

    elif isinstance(target_col, (list, tuple)):
        target_cols = list(target_col)

    else:
        target_cols = [target_col]

    # Step 4: Validate target columns
    resolved_targets = []

    for column in target_cols:

        column = resolve_column_name(df, column)

        if column not in target_columns:
            raise ValueError(
                f"'{column}' is not a valid numeric target column."
            )

        if column == date_col:
            raise ValueError(
                "Date and target columns must be different."
            )

        resolved_targets.append(column)

    target_cols = list(dict.fromkeys(resolved_targets))

    # Step 5: Select grouping columns
    group_cols = grouping_candidates.copy()

    print("\nSelected Date Column:", date_col)
    print("Selected Target Columns:", target_cols)
    print("Selected Grouping Columns:", group_cols)

    # Step 6: Run cleaning pipeline
    output_path = (
        Path(output_dir) / "cleaned_dataset.csv"
    )

    cleaned_df, cleaning_details = run_cleaning_pipeline(
        df=df.copy(),
        date_col=date_col,
        target_cols=target_cols,
        group_cols=group_cols if group_cols else None,
        missing_strategy=missing_strategy,
        outlier_strategy=outlier_strategy,
        output_path=output_path
    )

    # Preserve scalar return for single-target datasets
    selected_targets = (
        target_cols[0]
        if len(target_cols) == 1
        else target_cols
    )

    return (
        cleaned_df,
        cleaning_details,
        date_col,
        selected_targets
    )


def compare_forecasting_models(
    cleaned_df,
    date_col,
    target_col,
    train_ratio=0.80,
    group_cols=None
):

    print("\n================================")
    print(" AUTOMATED MODEL COMPARISON")
    print("================================")

    if not isinstance(cleaned_df.index, pd.DatetimeIndex):
        raise ValueError("Cleaned data must have a DatetimeIndex.")

    # Normalize targets
    target_cols = (
        [target_col]
        if isinstance(target_col, str)
        else list(target_col)
    )

    # Validate targets
    for column in target_cols:
        if column not in cleaned_df.columns:
            raise ValueError(
                f"Target column '{column}' not found."
            )

    # Preserve existing single-target workflow
    if not group_cols and len(target_cols) == 1:

        comparison_df, best_model, trained_models = (
            run_model_comparison(
                cleaned_df,
                date_col=date_col,
                target_col=target_cols[0],
                train_ratio=train_ratio
            )
        )

        if comparison_df.empty:
            raise ValueError("No models completed successfully.")

        print("\nBest Model:", best_model)

        return comparison_df, best_model, trained_models

    # Validate grouping columns
    for column in group_cols or []:
        if column not in cleaned_df.columns:
            raise ValueError(
                f"Grouping column '{column}' not found."
            )

    results = {}

    # Group-wise and target-wise model comparison
    if group_cols:

        grouped_data = cleaned_df.groupby(
            group_cols,
            sort=False,
            dropna=False
        )

    else:
        grouped_data = [(None, cleaned_df)]

    for group_name, group_df in grouped_data:

        for target in target_cols:

            print("\n--------------------------------")
            print("Group:", group_name)
            print("Target:", target)
            print("--------------------------------")

            series_df = group_df[
                [target]
            ].copy()

            if len(series_df) < 5:
                print("Insufficient records. Skipping.")
                continue

            comparison_df, best_model, trained_models = (
                run_model_comparison(
                    series_df,
                    date_col=date_col,
                    target_col=target,
                    train_ratio=train_ratio
                )
            )

            if comparison_df.empty:
                print("No models completed successfully.")
                continue

            result_key = (group_name, target)

            results[result_key] = {
                "comparison": comparison_df,
                "best_model": best_model,
                "trained_models": trained_models,
                "group": group_name,
                "target": target
            }

            print("Best Model:", best_model)

    if not results:
        raise ValueError(
            "No model comparisons completed successfully."
        )

    print("\nTotal Successful Comparisons:", len(results))

    return results



def generate_future_forecast(
    cleaned_df,
    target_col,
    date_col,
    best_model,
    periods=30,
    frequency=None,
    output_dir="Data/Processed",
    group_cols=None
):

    print("\n================================")
    print(" AUTOMATED FUTURE FORECASTING")
    print("================================")

    # Multi-target and group-wise forecasting
    if isinstance(best_model, dict):

        all_forecasts = []

        for result in best_model.values():

            group_name = result["group"]
            target = result["target"]
            selected_model = result["best_model"]

            print("\n--------------------------------")
            print("Group:", group_name)
            print("Target:", target)
            print("Selected Model:", selected_model)
            print("--------------------------------")

            group_df = cleaned_df.copy()

            # Filter the required group
            if group_cols:

                group_values = (
                    group_name
                    if isinstance(group_name, tuple)
                    else (group_name,)
                )

                for column, value in zip(
                    group_cols,
                    group_values
                ):
                    group_df = group_df[
                        group_df[column] == value
                    ]

            series_df = group_df[[target]].copy()

            # Generate forecast
            forecast_df = run_forecasting_pipeline(
                df=series_df,
                target_col=target,
                selected_model=selected_model,
                date_col=date_col,
                periods=periods,
                frequency=frequency
            )

            # Add group information
            if group_cols:

                group_values = (
                    group_name
                    if isinstance(group_name, tuple)
                    else (group_name,)
                )

                for column, value in zip(
                    group_cols,
                    group_values
                ):
                    forecast_df[column] = value

            forecast_df["Target"] = target
            forecast_df["Best_Model"] = selected_model

            all_forecasts.append(forecast_df)

        if not all_forecasts:
            raise ValueError("No future forecasts were generated.")

        final_forecast_df = pd.concat(
            all_forecasts,
            ignore_index=True
        )

    else:

        # Preserve original single-target workflow
        final_forecast_df = run_forecasting_pipeline(
            df=cleaned_df,
            target_col=target_col,
            selected_model=best_model,
            date_col=date_col,
            periods=periods,
            frequency=frequency
        )

    # Save forecast results
    output_path = (
        Path(output_dir) / "forecast_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_forecast_df.to_csv(
        output_path,
        index=False
    )

    print("\nFuture Forecast:")
    print(final_forecast_df)

    print("\nTotal Forecast Records:", len(final_forecast_df))
    print("Forecast saved:", output_path)

    return final_forecast_df


def run_automated_forecasting_engine(
    df,
    date_col=None,
    target_col=None,
    periods=30,
    missing_strategy="interpolate",
    outlier_strategy="keep",
    train_ratio=0.80,
    output_dir="Data/Processed"
):

    print("\n========================================")
    print("     AUTOMATED FORECASTING ENGINE")
    print("========================================")

    # STEP 1: Detect grouping columns
    detection = detect_dataset_columns(df)
    group_cols = detection.get("grouping_candidates", [])

    # STEP 2: Automatic detection and cleaning
    cleaned_df, cleaning_details, date_col, target_col = (
        prepare_forecasting_data(
            df=df,
            date_col=date_col,
            target_col=target_col,
            missing_strategy=missing_strategy,
            outlier_strategy=outlier_strategy,
            output_dir=output_dir
        )
    )

    if not cleaning_details["forecasting_ready"]:
        raise ValueError("Dataset is not ready for forecasting.")

    print("\nSelected Grouping Columns:", group_cols)
    print("Selected Target Columns:", target_col)

    # STEP 3: Compare forecasting models
    comparison_results = compare_forecasting_models(
        cleaned_df=cleaned_df,
        date_col=date_col,
        target_col=target_col,
        train_ratio=train_ratio,
        group_cols=group_cols if group_cols else None
    )

    # STEP 4: Handle single-target and multi-target results
    if isinstance(comparison_results, dict):

        print("\nMulti-target model comparison completed.")

        comparison_frames = []

        for key, result in comparison_results.items():

            comp_df = result["comparison"].copy()
            comp_df = comp_df.reset_index()

            if "index" in comp_df.columns:
                comp_df.rename(
                    columns={"index": "Model"},
                    inplace=True
                )

            comp_df["Group"] = str(result["group"])
            comp_df["Target"] = result["target"]

            comparison_frames.append(comp_df)

        comparison_df = pd.concat(
            comparison_frames,
            ignore_index=True
        )

        best_model = {
            key: result["best_model"]
            for key, result in comparison_results.items()
        }

        trained_models = {
            key: result["trained_models"]
            for key, result in comparison_results.items()
        }

        # STEP 5: Generate forecasts for every group and target
        forecast_df = generate_future_forecast(
            cleaned_df=cleaned_df,
            target_col=target_col,
            date_col=date_col,
            best_model=comparison_results,
            periods=periods,
            frequency=cleaning_details["frequency"],
            output_dir=output_dir,
            group_cols=group_cols if group_cols else None
        )

    else:

        # Original single-target workflow
        comparison_df, best_model, trained_models = comparison_results

        forecast_df = generate_future_forecast(
            cleaned_df=cleaned_df,
            target_col=target_col,
            date_col=date_col,
            best_model=best_model,
            periods=periods,
            frequency=cleaning_details["frequency"],
            output_dir=output_dir
        )

        # Ensure model names are saved as a column
        if "Model" not in comparison_df.columns:
            comparison_df = comparison_df.reset_index()

    if "index" in comparison_df.columns:
        comparison_df.rename(
            columns={"index": "Model"},
            inplace=True
        )

    # STEP 6: Save model comparison results
    comparison_path = (
        Path(output_dir) / "model_comparison_results.csv"
    )

    comparison_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    # STEP 7: Return all results
    results = {
        "cleaned_data": cleaned_df,
        "cleaning_details": cleaning_details,
        "date_column": date_col,
        "target_column": target_col,
        "group_columns": group_cols,
        "model_comparison": comparison_df,
        "best_model": best_model,
        "trained_models": trained_models,
        "forecast": forecast_df,
        "comparison_file": str(comparison_path)
    }

    print("\n========================================")
    print(" AUTOMATED FORECASTING COMPLETED")
    print("========================================")

    print("Selected Models:", best_model)
    print("Forecast Periods:", periods)
    print("Forecast Records:", len(forecast_df))

    return results
