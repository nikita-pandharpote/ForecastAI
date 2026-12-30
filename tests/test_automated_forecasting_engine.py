from pathlib import Path
import sys
import pandas as pd

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import project modules AFTER path setup
from src.automated_forecasting_engine import (
    prepare_forecasting_data,
    compare_forecasting_models
)


# =================================
# 1. LOAD SAMPLE DATASET
# =================================

DATA_PATH = (
    PROJECT_ROOT
    / "Data"
    / "Raw"
    / "store1_item1_sales.csv"
)

df = pd.read_csv(DATA_PATH)

print("\nOriginal Dataset:")
print(df.head())
print("Shape:", df.shape)


# =================================
# 2. AUTOMATIC DETECTION + CLEANING
# =================================

cleaned_df, cleaning_details, date_col, target_col = (
    prepare_forecasting_data(
        df=df,
        output_dir=PROJECT_ROOT / "Data" / "Processed"
    )
)


# =================================
# 3. DISPLAY RESULTS
# =================================

print("\n================================")
print(" AUTOMATED DATA PREPARATION")
print("================================")

print("Detected Date Column:", date_col)
print("Detected Target Column:", target_col)

print("\nCleaned Dataset:")
print(cleaned_df.head())

print("\nCleaning Details:")
for key, value in cleaning_details.items():
    print(f"{key}: {value}")


# =================================
# 4. VALIDATION
# =================================

assert not cleaned_df.empty
assert isinstance(cleaned_df.index, pd.DatetimeIndex)
assert cleaned_df[target_col].isnull().sum() == 0
assert cleaning_details["forecasting_ready"] is True

print("\nAutomated Data Preparation Test Passed!")

# =================================
# 5. MODEL COMPARISON
# =================================

comparison_df, best_model, trained_models = (
    compare_forecasting_models(
        cleaned_df=cleaned_df,
        date_col=date_col,
        target_col=target_col
    )
)

print("\nModel Comparison Results:")
print(comparison_df)

print("\nSelected Best Model:", best_model)
print("Successful Models:", list(trained_models.keys()))

assert not comparison_df.empty
assert best_model in comparison_df.index

print("\nAutomated Model Comparison Test Passed!")