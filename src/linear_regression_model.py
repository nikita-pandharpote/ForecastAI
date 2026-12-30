
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


# Step 1: Create Lag and Rolling Features
def create_features(series):

    df = pd.DataFrame({"sales": series})

    df["lag_1"] = df["sales"].shift(1)
    df["lag_7"] = df["sales"].shift(7)
    df["lag_14"] = df["sales"].shift(14)
    df["lag_30"] = df["sales"].shift(30)

    df["rolling_mean_7"] = (
        df["sales"].shift(1).rolling(window=7).mean()
    )

    df["rolling_mean_30"] = (
        df["sales"].shift(1).rolling(window=30).mean()
    )

    return df.dropna()


# Step 2: Split Features and Target
def prepare_ml_data(df, target_col="sales", train_ratio=0.8):

    X = df.drop(columns=[target_col])
    y = df[target_col]

    split_index = int(len(df) * train_ratio)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    return X_train, X_test, y_train, y_test


# Step 3: Train Baseline Linear Regression
def train_linear_regression(X_train, y_train):

    model = LinearRegression()

    model.fit(X_train, y_train)

    return model


# Step 4: Hyperparameter Tuning using Ridge and Lasso
def tune_linear_regression(X_train, y_train):

    print("\nStarting Linear Regression Hyperparameter Tuning...")

    models = {
        "Ridge": (
            Ridge(),
            {
                "alpha": [0.01, 0.1, 1, 10, 100]
            }
        ),

        "Lasso": (
            Lasso(max_iter=10000),
            {
                "alpha": [0.001, 0.01, 0.1, 1, 10]
            }
        )
    }

    time_split = TimeSeriesSplit(n_splits=3)

    best_model = None
    best_model_name = None
    best_score = float("inf")
    best_params = None

    for name, (model, param_grid) in models.items():

        print(f"\nTuning {name}...")

        search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=time_split,
            n_jobs=-1
        )

        search.fit(X_train, y_train)

        cv_mae = -search.best_score_

        print("Best Parameters:", search.best_params_)
        print("Cross-Validation MAE:", cv_mae)

        if cv_mae < best_score:
            best_score = cv_mae
            best_model = search.best_estimator_
            best_model_name = name
            best_params = search.best_params_

    print("\nBest Model:", best_model_name)
    print("Best Parameters:", best_params)
    print("Best Cross-Validation MAE:", best_score)

    return best_model, best_model_name, best_params


# Step 5: Predict
def predict_linear_regression(model, X_test):

    predictions = model.predict(X_test)

    return pd.Series(
        predictions,
        index=X_test.index,
        name="Predicted"
    )


# Step 6: Evaluate
def evaluate_linear_regression(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    non_zero = actual != 0

    mape = (
        np.mean(
            np.abs(
                (actual[non_zero] - predicted[non_zero])
                / actual[non_zero]
            )
        ) * 100
        if non_zero.any()
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }
