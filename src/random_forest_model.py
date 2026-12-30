
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit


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


# Step 2: Split Data
def prepare_ml_data(df, target_col="sales", train_ratio=0.8):

    X = df.drop(columns=[target_col])
    y = df[target_col]

    split_index = int(len(df) * train_ratio)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    return X_train, X_test, y_train, y_test


# Step 3: Train Random Forest
# Step 3: Train Random Forest (Tuned Model)
def train_random_forest(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model

# Step 4: Hyperparameter Tuning
def tune_random_forest(X_train, y_train):

    print("\nStarting Random Forest Hyperparameter Tuning...")

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": [1.0, "sqrt", "log2"]
    }

    model = RandomForestRegressor(
        random_state=42,
        n_jobs=1
    )

    time_split = TimeSeriesSplit(n_splits=3)

    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=15,
        scoring="neg_mean_absolute_error",
        cv=time_split,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    random_search.fit(X_train, y_train)

    print("\nRandom Forest Tuning Completed!")

    print("\nBest Parameters:")
    print(random_search.best_params_)

    print("\nBest Cross-Validation MAE:")
    print(-random_search.best_score_)

    return random_search.best_estimator_, random_search.best_params_


# Step 5: Predict
def predict_random_forest(model, X_test):

    predictions = model.predict(X_test)

    return pd.Series(
        predictions,
        index=X_test.index,
        name="Predicted"
    )


# Step 6: Evaluate
def evaluate_random_forest(actual, predicted):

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
