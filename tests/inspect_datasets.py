from pathlib import Path
import pandas as pd

for f in Path("Data/Raw").glob("*.csv"):
    df = pd.read_csv(f)

    print("\n" + "=" * 60)
    print("FILE:", f.name)
    print("SHAPE:", df.shape)
    print("MISSING:", df.isna().sum().to_dict())
    print("NUMERIC:", df.select_dtypes(include="number").columns.tolist())
    print("CATEGORICAL:", df.select_dtypes(exclude="number").columns.tolist())

    for col in df.columns:
        if any(word in col.lower() for word in ["date", "time", "month", "week"]):
            dates = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
            print(
                "DATE COLUMN:", col,
                "| VALID:", dates.notna().sum(),
                "| MIN:", dates.min(),
                "| MAX:", dates.max()
            )
