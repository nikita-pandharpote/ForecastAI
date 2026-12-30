
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_comparison import run_model_comparison
from src.forecasting_pipeline import run_forecasting_pipeline


# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

DATA_PATH = PROJECT_ROOT / "Data" / "Processed" / "cleaned_store1_item1.csv"

DATE_COL = "date"
TARGET_COL = "sales"
FORECAST_PERIODS = 30

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded Successfully")
print("Shape:", df.shape)
print(df.head())


# ==========================================
# 2. COMPARE ALL SIX MODELS
# ==========================================

comparison_df, best_model, trained_models = run_model_comparison(
    df,
    date_col=DATE_COL,
    target_col=TARGET_COL
)

comparison_path = (
    PROJECT_ROOT / "Data" / "Processed" / "model_comparison_results.csv"
)

comparison_df.to_csv(comparison_path, index=False)

print("\nBest Model Selected:", best_model)
print("Successful Models:", list(trained_models.keys()))


# ==========================================
# 3. FUTURE FORECASTING
# ==========================================

print("\n===================================")
print(" FUTURE FORECASTING")
print("===================================")

forecast_df = run_forecasting_pipeline(
    df=df,
    target_col=TARGET_COL,
    selected_model=best_model,
    date_col=DATE_COL,
    periods=FORECAST_PERIODS
)


# ==========================================
# 4. SAVE FORECAST RESULTS
# ==========================================

forecast_path = (
    PROJECT_ROOT / "Data" / "Processed" / "forecast_results.csv"
)

forecast_df.to_csv(forecast_path, index=False)

print("\nForecast Results:")
print(forecast_df)

print("\nForecast saved:", forecast_path)
print("\nSix-model comparison and future forecasting completed!")
