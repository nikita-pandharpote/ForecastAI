
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.automated_forecasting_engine import (
    run_automated_forecasting_engine
)


# ==========================================
# 1. LOAD RAW DATASET
# ==========================================
DATA_PATH = (
    PROJECT_ROOT
    / "Data"
    / "Raw"
    / "messy_sales.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "Data" / "Processed"

df = pd.read_csv(DATA_PATH)

print("\nRaw Dataset Loaded")
print("Shape:", df.shape)
print(df.head())


# ==========================================
# 2. RUN COMPLETE AUTOMATED ENGINE
# ==========================================

results = run_automated_forecasting_engine(
    df=df,
    date_col="Date",
    target_col="Sales",
    periods=3,
    missing_strategy="interpolate",
    outlier_strategy="keep",
    train_ratio=0.80,
    output_dir=OUTPUT_DIR
)


# ==========================================
# 3. DISPLAY FINAL RESULTS
# ==========================================

print("\n====================================")
print(" FINAL AUTOMATED ENGINE RESULTS")
print("====================================")

print("\nSelected Model:")
print(results["best_model"])

print("\nModel Comparison:")
print(results["model_comparison"])

print("\nFuture Forecast:")
print(results["forecast"])


# ==========================================
# 4. VALIDATE RESULTS
# ==========================================

assert results["cleaning_details"]["forecasting_ready"] is True

assert not results["model_comparison"].empty

assert results["best_model"] in results["trained_models"]

assert len(results["forecast"]) == 3

assert results["forecast"]["Predicted"].notna().all()

assert (
    OUTPUT_DIR / "cleaned_dataset.csv"
).exists()

assert (
    OUTPUT_DIR / "data_quality_report.txt"
).exists()

assert (
    OUTPUT_DIR / "model_comparison_results.csv"
).exists()

assert (
    OUTPUT_DIR / "forecast_results.csv"
).exists()

print("\nAll Integration Tests Passed!")
print("Automated Forecasting Engine is Working Successfully!")
