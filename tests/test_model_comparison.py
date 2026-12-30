
from pathlib import Path
import sys
import pandas as pd

# ==========================================
# PROJECT ROOT SETUP
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================
# IMPORT COMPARISON MODULE
# ==========================================

from src.model_selection_strategy import select_eligible_models
from src.model_comparison import resolve_column_name, run_model_comparison


# ==========================================
# LOAD CLEANED DATASET
# ==========================================

DATA_PATH = (
    PROJECT_ROOT
    / "Data"
    / "Processed"
    / "cleaned_store1_item1.csv"
)

df = pd.read_csv("Data/Raw/store1_item1_sales.csv")

print("\nDataset Loaded Successfully")
print("Dataset Shape:", df.shape)
print(df.head())

# ==========================================
# CASE-INSENSITIVE DATE HANDLING
# ==========================================

date_col = resolve_column_name(df, "date")

df[date_col] = pd.to_datetime(
    df[date_col],
    errors="coerce",
    dayfirst=True
)

# Remove invalid dates
df = df.dropna(subset=[date_col])

# Sort using the actual column name
df = df.sort_values(date_col)

# Remove duplicate dates
df = df.drop_duplicates(
    subset=[date_col],
    keep="last"
).reset_index(drop=True)

# ==========================================
# RUN ALL SIX MODELS
# ==========================================

comparison_df, best_model, trained_models = (
    run_model_comparison(
        df,
        date_col=date_col,
        target_col="sales",
        train_ratio=0.80
    )
)


# ==========================================
# DISPLAY FINAL RESULTS
# ==========================================

print("\n===================================")
print(" SIX MODEL PERFORMANCE COMPARISON")
print("===================================")

print(comparison_df.round(2))

print("\nBest Model:", best_model)

print("\nSuccessfully Trained Models:")

for model_name in trained_models:
    print("-", model_name)


# ==========================================
# SAVE COMPARISON RESULTS
# ==========================================

OUTPUT_PATH = (
    PROJECT_ROOT
    / "Data"
    / "Processed"
    / "model_comparison_results.csv"
)

comparison_df.to_csv(OUTPUT_PATH)

print("\nComparison Results Saved:")
print(OUTPUT_PATH)
