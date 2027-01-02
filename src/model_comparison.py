import os
import numpy as np
import pandas as pd
from src.model_selection_strategy import select_eligible_models

from src.simple_forecasting_models import (
    naive_forecast,
    moving_average_forecast,
    drift_forecast,
    simple_exponential_smoothing_forecast
)

from src.arima_model import (
    train_arima_model,
    predict_arima
)

from src.prophet_model import (
    prepare_prophet_data,
    train_prophet_model,
    forecast_prophet
)

from src.holt_winters_model import (
    train_holt_winters_model,
    forecast_holt_winters
)

from src.linear_regression_model import (
    create_features,
    train_linear_regression,
    predict_linear_regression
)

from src.random_forest_model import (
    train_random_forest,
    predict_random_forest
)

from src.decision_tree_model import (
    train_decision_tree,
    predict_decision_tree
)

from src.model_evaluation import (
    calculate_metrics,
    compare_models
)


# ==================================================
# 1. COLUMN NAME RESOLUTION
# ==================================================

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


# ==================================================
# 2. FREQUENCY DETECTION
# ==================================================

def get_forecasting_frequency(index):

    index = pd.DatetimeIndex(
        pd.to_datetime(index)
    ).sort_values()

    if len(index) < 2:
        raise ValueError(
            "At least 2 dates are required."
        )

    frequency = pd.infer_freq(index)

    if frequency is not None:
        return frequency

    median_days = (
        index.to_series()
        .diff()
        .dropna()
        .dt.total_seconds()
        .median() / 86400
    )

    if 27 <= median_days <= 32:
        return "MS"

    elif 89 <= median_days <= 92:
        return "QS"

    elif 360 <= median_days <= 370:
        return "YS"

    elif 6 <= median_days <= 8:
        return "D"

    elif 13 <= median_days <= 15:
        return "2W"

    raise ValueError(
        "Could not determine dataset frequency."
    )


# ==================================================
# 3. SEASONAL PERIOD DETECTION
# ==================================================

def get_seasonal_periods(frequency):

    if frequency.startswith(("D", "B")):
        return 7

    if frequency.startswith("W"):
        return 52

    if frequency.startswith(("M", "ME")):
        return 12

    if frequency.startswith(("Q", "QE")):
        return 4

    raise ValueError(
        f"Holt-Winters seasonal period not configured "
        f"for frequency: {frequency}"
    )


# ==================================================
# 4. RECURSIVE ML FORECASTING
# ==================================================

def recursive_ml_forecast(
    model,
    history,
    periods,
    predict_function
):

    history = list(history)
    predictions = []

    for _ in range(periods):

        if len(history) < 30:
            raise ValueError(
                "At least 30 historical observations are required."
            )

        features = pd.DataFrame([{
            "lag_1": history[-1],
            "lag_7": history[-7],
            "lag_14": history[-14],
            "lag_30": history[-30],
            "rolling_mean_7": np.mean(history[-7:]),
            "rolling_mean_30": np.mean(history[-30:])
        }])

        prediction = predict_function(
            model,
            features
        )

        prediction = float(
            np.asarray(prediction).reshape(-1)[0]
        )

        predictions.append(prediction)
        history.append(prediction)

    return predictions


# ==================================================
# 5. DATA PREPARATION
# ==================================================

def prepare_comparison_data(
    df,
    date_col,
    target_col
):

    df = df.copy()

    # Resolve target column
    target_col = resolve_column_name(
        df,
        target_col
    )

    # Case 1: Date is already a DatetimeIndex
    if isinstance(df.index, pd.DatetimeIndex):

        index_name = df.index.name

        if index_name is None:
            df.index.name = date_col

        elif str(index_name).strip().lower() != str(date_col).strip().lower():
            raise ValueError(
                f"Date column '{date_col}' does not match "
                f"DatetimeIndex name '{index_name}'."
            )

        date_col = df.index.name

    # Case 2: Date is a normal DataFrame column
    else:

        date_col = resolve_column_name(
            df,
            date_col
        )

        df[date_col] = pd.to_datetime(
            df[date_col],
            errors="coerce"
        )

        df = df.dropna(
            subset=[date_col]
        )

        df = df.set_index(date_col)

    # Convert index to datetime
    df.index = pd.to_datetime(
        df.index,
        errors="coerce"
    )

    df = df.loc[
        ~df.index.isna()
    ]

    df = df.sort_index()

    # Validate target
    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found."
        )

    df[target_col] = pd.to_numeric(
        df[target_col],
        errors="coerce"
    )

    if df[target_col].isnull().any():
        raise ValueError(
            "Target column contains missing or non-numeric values. "
            "Clean the dataset before model comparison."
        )

    if not np.isfinite(
        df[target_col].to_numpy()
    ).all():

        raise ValueError(
            "Target contains infinite values."
        )

    if not df.index.is_unique:
        raise ValueError(
            "Duplicate dates found in dataset."
        )

    if len(df) < 5:
        raise ValueError(
            "At least 5 records are required for model comparison."
        )

    return df, date_col, target_col


# ==================================================
# 6. MAIN MODEL COMPARISON
# ==================================================

def run_model_comparison(
    df,
    date_col="date",
    target_col="Sales",
    train_ratio=0.80
):

    print("\n===================================")
    print(" AUTOMATED MODEL COMPARISON")
    print("===================================")

    # ----------------------------------------------
    # DATA PREPARATION
    # ----------------------------------------------

    if not 0 < train_ratio < 1:
        raise ValueError(
            "train_ratio must be between 0 and 1."
        )

    df, date_col, target_col = prepare_comparison_data(
        df=df,
        date_col=date_col,
        target_col=target_col
    )

    series = df[target_col].copy()

    print("\nSelected Date Column:", date_col)
    print("Selected Target Column:", target_col)
    print("Dataset Records:", len(series))

    # ----------------------------------------------
    # MODEL SELECTION
    # ----------------------------------------------

    eligible_models = list(
        select_eligible_models(len(series))
        )
    ENABLE_CHRONOS = (
        os.getenv("FORECASTAI_ENABLE_CHRONOS", "true").lower()
        in ("true", "1", "yes")
        )
    if not ENABLE_CHRONOS and "Chronos" in eligible_models:
        eligible_models.remove("Chronos")
        print("\nChronos disabled by deployment configuration.")
        print("\nEligible Models:")
        print(eligible_models)
        model_results = {}
        trained_models = {}

    # ----------------------------------------------
    # FREQUENCY DETECTION
    # ----------------------------------------------

    frequency = get_forecasting_frequency(
        series.index
    )

    # ----------------------------------------------
    # CHRONOLOGICAL TRAIN / TEST SPLIT
    # ----------------------------------------------

    test_size = max(
        2,
        int(np.ceil(len(series) * (1 - train_ratio)))
    )

    split_index = len(series) - test_size

    train = series.iloc[:split_index]
    test = series.iloc[split_index:]

    if len(train) < 3 or len(test) < 2:
        raise ValueError(
            "Insufficient records for chronological model evaluation."
        )

    test_actual = test.to_numpy()

    print("\nDetected Frequency:", frequency)
    print("Training Records:", len(train))
    print("Testing Records:", len(test))

    print(
        "\nTraining Period:",
        train.index.min(),
        "to",
        train.index.max()
    )

    print(
        "Testing Period:",
        test.index.min(),
        "to",
        test.index.max()
    )

    # ==============================================
    # 7. SIMPLE FORECASTING MODELS
    # ==============================================

    simple_model_functions = {

        "Naive": lambda: naive_forecast(
            train,
            periods=len(test)
        ),

        "Moving Average": lambda: moving_average_forecast(
            train,
            periods=len(test),
            window=3
        ),

        "Drift": lambda: drift_forecast(
            train,
            periods=len(test)
        ),

        "Simple Exponential Smoothing": lambda:
            simple_exponential_smoothing_forecast(
                train,
                periods=len(test),
                alpha=0.3
            )
    }

    for model_name, forecast_function in simple_model_functions.items():

        if model_name not in eligible_models:
            continue

        print(f"\nEvaluating {model_name}...")

        try:

            predictions = np.asarray(
                forecast_function()
            ).reshape(-1)

            if len(predictions) != len(test):
                raise ValueError(
                    "Prediction length mismatch."
                )

            model_results[model_name] = calculate_metrics(
                test_actual,
                predictions
            )

            print(f"{model_name} completed.")

        except Exception as error:

            print(
                f"{model_name} skipped:",
                error
            )

    # ==============================================
    # 8. ARIMA
    # ==============================================

    if "ARIMA" in eligible_models:

        print("\nTraining ARIMA...")

        try:

            arima_model = train_arima_model(
                train
            )

            arima_predictions = predict_arima(
                arima_model,
                test
            )

            arima_predictions = np.asarray(
                arima_predictions
            ).reshape(-1)

            if len(arima_predictions) != len(test):
                raise ValueError(
                    "ARIMA prediction length mismatch."
                )

            model_results["ARIMA"] = calculate_metrics(
                test_actual,
                arima_predictions
            )

            trained_models["ARIMA"] = arima_model

            print("ARIMA completed.")

        except Exception as error:

            print("ARIMA skipped:", error)

    # ==============================================
    # 9. PROPHET
    # ==============================================

    if "Prophet" in eligible_models:

        print("\nTraining Prophet...")

        try:

            prophet_input = (
                series.rename_axis(date_col)
                .reset_index()
            )

            prophet_df = prepare_prophet_data(
                prophet_input,
                date_col,
                target_col
            )

            prophet_train = prophet_df.iloc[
                :split_index
            ].copy()

            prophet_test = prophet_df.iloc[
                split_index:
            ].copy()

            prophet_model = train_prophet_model(
                prophet_train
            )

            prophet_forecast = forecast_prophet(
                prophet_model,
                periods=len(prophet_test),
                freq=frequency
            )

            prophet_actual = prophet_test[
                "y"
            ].to_numpy()

            prophet_predictions = prophet_forecast[
                "Predicted"
            ].to_numpy()

            if len(prophet_predictions) != len(test):
                raise ValueError(
                    "Prophet prediction length mismatch."
                )

            model_results["Prophet"] = calculate_metrics(
                prophet_actual,
                prophet_predictions
            )

            trained_models["Prophet"] = prophet_model

            print("Prophet completed.")

        except Exception as error:

            print("Prophet skipped:", error)

    # ==============================================
    # 10. HOLT-WINTERS
    # ==============================================

    if "Holt-Winters" in eligible_models:

        print("\nTraining Holt-Winters...")

        try:

            seasonal_periods = get_seasonal_periods(
                frequency
            )

            if len(train) < 2 * seasonal_periods:

                print(
                    "Holt-Winters skipped: "
                    "Not enough history for two seasonal cycles."
                )

            else:

                hw_model = train_holt_winters_model(
                    train,
                    seasonal_periods=seasonal_periods
                )

                hw_predictions = forecast_holt_winters(
                    hw_model,
                    periods=len(test)
                )

                hw_predictions = np.asarray(
                    hw_predictions
                ).reshape(-1)

                if len(hw_predictions) != len(test):
                    raise ValueError(
                        "Holt-Winters prediction length mismatch."
                    )

                model_results["Holt-Winters"] = calculate_metrics(
                    test_actual,
                    hw_predictions
                )

                trained_models["Holt-Winters"] = hw_model

                print("Holt-Winters completed.")

        except Exception as error:

            print("Holt-Winters skipped:", error)
   
        # ==============================================
    # 11. CHRONOS-3
    # ==============================================

    if "Chronos" in eligible_models:

        print("\nEvaluating Chronos-3...")

        try:
            # Lazy import: load Chronos only when required.
            from src.chronos_model import chronos_forecast

            chronos_predictions = chronos_forecast(
                train,
                forecast_horizon=len(test)
            )

            chronos_predictions = np.asarray(
                chronos_predictions
            ).flatten()

            if len(chronos_predictions) != len(test):
                raise ValueError(
                    "Chronos prediction length mismatch."
                )

            model_results["Chronos"] = calculate_metrics(
                test_actual,
                chronos_predictions
            )

            print("Chronos-3 evaluation completed.")

        except Exception as error:
            print("Chronos-3 skipped:", error)

    # ==============================================
    # 12. MACHINE LEARNING MODELS
    # ==============================================

    ml_models = [
        "Linear Regression",
        "Random Forest",
        "Decision Tree"
    ]

    selected_ml_models = [
        model
        for model in ml_models
        if model in eligible_models
    ]

    if selected_ml_models:

        if len(train) < 60:

            print(
                "\nML models skipped: "
                "At least 60 training records are required."
            )

        else:

            try:

                # Standardize internal feature target name.
                # This allows create_features() to work with
                # Temperature, Revenue, Demand, etc.
                feature_input = train.rename("sales")

                feature_df = create_features(
                    feature_input
                )

                if len(feature_df) < 20:

                    print(
                        "\nML models skipped: "
                        "Not enough usable lag-feature records."
                    )

                else:

                    X_train = feature_df.drop(
                        columns=["sales"]
                    )

                    y_train = feature_df["sales"]

                    print(
                        "\nML Training Records:",
                        len(X_train)
                    )

                    # ----------------------------------
                    # LINEAR REGRESSION
                    # ----------------------------------

                    if "Linear Regression" in selected_ml_models:

                        print("\nTraining Linear Regression...")

                        try:

                            lr_model = train_linear_regression(
                                X_train,
                                y_train
                            )

                            lr_predictions = recursive_ml_forecast(
                                lr_model,
                                train.to_list(),
                                len(test),
                                predict_linear_regression
                            )

                            model_results["Linear Regression"] = calculate_metrics(
                                test_actual,
                                lr_predictions
                            )

                            trained_models["Linear Regression"] = lr_model

                            print("Linear Regression completed.")

                        except Exception as error:

                            print(
                                "Linear Regression skipped:",
                                error
                            )

                    # ----------------------------------
                    # RANDOM FOREST
                    # ----------------------------------

                    if "Random Forest" in selected_ml_models:

                        print("\nTraining Random Forest...")

                        try:

                            rf_model = train_random_forest(
                                X_train,
                                y_train
                            )

                            rf_predictions = recursive_ml_forecast(
                                rf_model,
                                train.to_list(),
                                len(test),
                                predict_random_forest
                            )

                            model_results["Random Forest"] = calculate_metrics(
                                test_actual,
                                rf_predictions
                            )

                            trained_models["Random Forest"] = rf_model

                            print("Random Forest completed.")

                        except Exception as error:

                            print(
                                "Random Forest skipped:",
                                error
                            )

                    # ----------------------------------
                    # DECISION TREE
                    # ----------------------------------

                    if "Decision Tree" in selected_ml_models:

                        print("\nTraining Decision Tree...")

                        try:

                            dt_model = train_decision_tree(
                                X_train,
                                y_train
                            )

                            dt_predictions = recursive_ml_forecast(
                                dt_model,
                                train.to_list(),
                                len(test),
                                predict_decision_tree
                            )

                            model_results["Decision Tree"] = calculate_metrics(
                                test_actual,
                                dt_predictions
                            )

                            trained_models["Decision Tree"] = dt_model

                            print("Decision Tree completed.")

                        except Exception as error:

                            print(
                                "Decision Tree skipped:",
                                error
                            )

            except Exception as error:

                print(
                    "ML feature preparation failed:",
                    error
                )

    # ==============================================
    # 12. FINAL MODEL COMPARISON
    # ==============================================

    if not model_results:

        raise RuntimeError(
            "No forecasting model completed successfully. "
            "Try a larger dataset or check its date frequency."
        )

    comparison_df, best_model = compare_models(
        model_results
    )

    print("\n===================================")
    print(" FINAL MODEL COMPARISON")
    print("===================================")

    print(comparison_df)

    print("\nBest Model:", best_model)

    print(
        "\nSuccessfully Evaluated Models:",
        list(model_results.keys())
    )

    print(
        "\nRetained Trained Models:",
        list(trained_models.keys())
    )

    return comparison_df, best_model, trained_models
