
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error


def prepare_prophet_data(df, date_col, target_col):

    # Select required columns
    prophet_df = df[[date_col, target_col]].copy()

    # Rename columns as required by Prophet
    prophet_df.columns = ["ds", "y"]

    # Convert date column
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])

    # Convert target column to numeric
    prophet_df["y"] = pd.to_numeric(
        prophet_df["y"], errors="coerce"
    )

    # Remove invalid records
    prophet_df = prophet_df.dropna()

    # Sort by date
    prophet_df = prophet_df.sort_values("ds")

    return prophet_df


def train_prophet_model(train_data):

    # Initialize Prophet model
    model = Prophet(
        yearly_seasonality="auto",
        weekly_seasonality=False,
        daily_seasonality=False
    )

    # Train the model
    model.fit(train_data)

    print("\nProphet Model Training Completed!")

    return model


def forecast_prophet(model, periods=8, freq="MS"):

    # Generate future dates
    future = model.make_future_dataframe(
        periods=periods,
        freq=freq
    )

    # Generate predictions
    forecast = model.predict(future)

    # Return only forecasted values
    predictions = forecast[["ds", "yhat"]].tail(periods)

    predictions = predictions.set_index("ds")

    predictions.index.name = "Date"
    predictions.columns = ["Predicted"]

    return predictions
def evaluate_prophet(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    nonzero = actual != 0

    mape = (
        np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
        if np.any(nonzero)
        else np.nan
    )

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }

    print("\nProphet Model Evaluation")
    print("------------------------")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

    return metrics