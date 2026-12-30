def select_eligible_models(n_records):

    if n_records < 5:
        raise ValueError(
            "At least 5 records are required for forecasting."
        )

    elif n_records < 30:
        return [
            "Naive",
            "Moving Average",
            "Drift",
            "Simple Exponential Smoothing"
        ]

    elif n_records < 100:
        return [
            "Naive",
            "Moving Average",
            "Drift",
            "Simple Exponential Smoothing",
            "ARIMA",
            "Prophet",
            "Holt-Winters",
            "Chronos"
        ]

    else:
        return [
            "Naive",
            "Moving Average",
            "Drift",
            "Simple Exponential Smoothing",
            "ARIMA",
            "Prophet",
            "Holt-Winters",
            "Linear Regression",
            "Random Forest",
            "Decision Tree",
            "Chronos"
        ]