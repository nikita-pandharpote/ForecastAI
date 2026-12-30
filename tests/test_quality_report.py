import pandas as pd

from src.data_quality_report import generate_quality_report

# Sample dataset
df = pd.DataFrame({
    "Sales": [100, 200, 300, 400]
})

df.index = pd.date_range(
    start="2024-01-01",
    periods=4,
    freq="MS"
)

# Generate report
issues = generate_quality_report(
    df=df,
    date_col="Date",
    target_col="Sales",
    frequency="MS",
    missing_dates=[],
    missing_strategy="interpolate",
    outlier_strategy="cap",
    forecasting_ready=True
)

print("\nReturned Issues:", issues)