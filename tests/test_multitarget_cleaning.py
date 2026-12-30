import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning_pipeline import run_cleaning_pipeline


DATA_PATH = PROJECT_ROOT / "Data" / "Raw" / "4_factory_energy_monthly.csv"

df = pd.read_csv(DATA_PATH)

cleaned_df, cleaning_details = run_cleaning_pipeline(
    df=df,
    date_col="month",
    target_cols=["energy_kwh", "machine_hours"],
    missing_strategy="interpolate",
    outlier_strategy="cap",
    output_path=PROJECT_ROOT / "Data" / "Processed" / "factory_multitarget_cleaned.csv",
    group_cols=["plant"]
)

print("\n========== MULTI-TARGET CLEANING RESULT ==========")
print("Final shape:", cleaned_df.shape)
print("Plants:", cleaned_df["plant"].nunique())
print("\nRecords per plant:")
print(cleaned_df.groupby("plant").size())
print("\nDistinct target values per plant:")
print(cleaned_df.groupby("plant")[["energy_kwh", "machine_hours"]].nunique())
print("\nCleaning details:")
for key, value in cleaning_details.items():
    print(key, ":", value)

assert cleaned_df["plant"].nunique() == 3
assert cleaned_df.groupby("plant").size().eq(84).all()
assert cleaned_df[["energy_kwh", "machine_hours"]].notna().all().all()
assert cleaning_details["forecasting_ready"] is True

print("\nMULTI-TARGET CLEANING TEST PASSED!")
