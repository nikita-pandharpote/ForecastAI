
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.model_selection import TimeSeriesSplit


# Step 1: Prepare ARIMA Data
def prepare_arima_data(df, target_col):

    series = df[target_col].copy()

    series = pd.to_numeric(series, errors="coerce")
    series = series.dropna()
    series = series.sort_index()

    if isinstance(series.index, pd.DatetimeIndex):
        if series.index.freq is None:
            inferred_freq = pd.infer_freq(series.index)

            if inferred_freq is not None:
                series = series.asfreq(inferred_freq)

    return series


# Step 2: Split Data Chronologically
def split_arima_data(series, train_ratio=0.8):

    split_index = int(len(series) * train_ratio)

    train = series.iloc[:split_index]
    test = series.iloc[split_index:]

    return train, test


# Step 3: Train ARIMA Model
def train_arima_model(train, order=(3,0,0)):

    model = ARIMA(
        train,
        order=order
    )

    fitted_model = model.fit()

    return fitted_model


# Step 4: Tune ARIMA Hyperparameters
def tune_arima_model(train):

    print("\nStarting ARIMA Hyperparameter Tuning...")

    p_values = [0, 1, 2, 3]
    d_values = [0, 1]
    q_values = [0, 1, 2, 3]

    orders = [
        (p, d, q)
        for p in p_values
        for d in d_values
        for q in q_values
    ]

    time_split = TimeSeriesSplit(n_splits=3)

    best_order = None
    best_score = float("inf")

    for order in orders:

        fold_errors = []

        for train_index, val_index in time_split.split(train):

            fold_train = train.iloc[train_index]
            fold_val = train.iloc[val_index]

            try:

                model = ARIMA(
                    fold_train,
                    order=order
                )

                fitted_model = model.fit()

                predictions = fitted_model.forecast(
                    steps=len(fold_val)
                )

                mae = np.mean(
                    np.abs(
                        fold_val.values - predictions.values
                    )
                )

                fold_errors.append(mae)

            except Exception:
                continue

        if fold_errors:

            average_mae = np.mean(fold_errors)

            print(
                f"ARIMA{order} | "
                f"CV MAE: {average_mae:.4f}"
            )

            if average_mae < best_score:

                best_score = average_mae
                best_order = order

    if best_order is None:
        raise ValueError("ARIMA tuning failed for all parameter combinations.")

    print("\nARIMA Tuning Completed!")
    print("Best Order:", best_order)
    print("Best Cross-Validation MAE:", best_score)

    return best_order, best_score


# Step 5: Generate Predictions
def predict_arima(model, test):

    predictions = model.forecast(
        steps=len(test)
    )

    predictions.index = test.index

    return predictions


# Step 6: Evaluate ARIMA Model
def evaluate_arima(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    non_zero = actual != 0

    if non_zero.any():
        mape = np.mean(
            np.abs(
                (actual[non_zero] - predicted[non_zero])
                / actual[non_zero]
            )
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }
