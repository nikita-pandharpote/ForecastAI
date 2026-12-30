
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.column_detection import detect_columns


# Test dataset with different column names
df = pd.DataFrame({
    "TIMESTAMP": pd.date_range(
        "2024-01-01",
        periods=120,
        freq="D"
    ),
    "Temperature": range(120),
    "Humidity": range(50, 170),
    "Store_ID": range(1, 121)
})

date_columns, target_columns = detect_columns(df)

print("\nDATASET COLUMNS")
print(df.columns.tolist())

print("\nDETECTED DATE COLUMNS")
print(date_columns)

print("\nDETECTED TARGET COLUMNS")
print(target_columns)

# ==========================================
# TEST 2: MIXED CASE AND NUMERIC STRINGS
# ==========================================

df2 = pd.DataFrame({
    "OrderDate": pd.date_range(
        "2024-01-01",
        periods=10,
        freq="D"
    ),
    "REVENUE": [
        "1200", "1300", "1250", "1400", "1500",
        "1600", "1550", "1700", "1800", "1900"
    ],
    "Demand": [
        "100", "110", "105", "120", "130",
        "140", "135", "150", "160", "170"
    ],
    "Customer_ID": range(1, 11)
})

date_columns2, target_columns2 = detect_columns(df2)

print("\n===================================")
print("TEST 2: MIXED CASE DATASET")
print("===================================")

print("Date Columns:", date_columns2)
print("Target Columns:", target_columns2)

# ==========================================
# TEST 3: DIFFERENT DATE FORMATS
# ==========================================

df3 = pd.DataFrame({
    "Date_ISO": [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
        "2024-01-05"
    ],
    "Date_DMY": [
        "01-01-2024",
        "02-01-2024",
        "03-01-2024",
        "04-01-2024",
        "05-01-2024"
    ],
    "Date_Slash": [
        "01/01/2024",
        "02/01/2024",
        "03/01/2024",
        "04/01/2024",
        "05/01/2024"
    ],
    "Revenue": [100, 120, 130, 140, 150]
})

date_columns3, target_columns3 = detect_columns(df3)

print("\n===================================")
print("TEST 3: DIFFERENT DATE FORMATS")
print("===================================")

print("Date Columns:", date_columns3)
print("Target Columns:", target_columns3)