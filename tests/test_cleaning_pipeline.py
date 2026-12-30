
import pandas as pd
from pathlib import Path
import sys

# Find project root automatically
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python search path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning_pipeline import run_cleaning_pipeline


# Load messy dataset
DATA_PATH = "Data/Raw/store1_item1_sales.csv"

df = pd.read_csv(DATA_PATH)


# Run complete cleaning pipeline
cleaned_df, cleaning_details = run_cleaning_pipeline(
    df=df,
    date_col="date",
    target_col="sales",
    missing_strategy="interpolate",
    outlier_strategy="cap",
    output_path="Data/Processed/cleaned_store1_item1.csv"
)


print("\n========== FINAL PIPELINE RESULT ==========")

print("\nCleaned Dataset:")
print(cleaned_df)

print("\nCleaning Details:")
for key, value in cleaning_details.items():
    print(key, ":", value)

print("\nFinal Dataset Shape:", cleaned_df.shape)
