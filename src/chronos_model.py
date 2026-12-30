
import torch
import pandas as pd
from chronos import Chronos3Pipeline


def chronos_forecast(series, forecast_horizon=12):

    # Load pretrained Chronos-3
    pipeline = Chronos3Pipeline.from_pretrained(
        "amazon/chronos-3",
        device_map="cpu",
        dtype=torch.float32
    )

    # Convert historical values into a 3D tensor
    context = torch.tensor(
        series.values,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    # Generate forecast
    forecast = pipeline.predict(
        context,
        prediction_length=forecast_horizon
    )

    # Extract median forecast for the first variate
    predictions = (
        forecast[0][0]
        .median(dim=0)
        .values
        .numpy()
    )

    return predictions
