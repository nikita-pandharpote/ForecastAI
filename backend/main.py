
from pathlib import Path

import json
import pandas as pd

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.automated_forecasting_engine import (
    run_automated_forecasting_engine
)


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Automated Forecasting Engine API",
    description="API for automated time-series forecasting",
    version="1.0.0"
)


# Allow communication from Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Automated Forecasting Engine API is running!"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# ==========================================
# FORECASTING API
# ==========================================

@app.post("/forecast")
def generate_forecast(
    file: UploadFile = File(...),
    date_col: str | None = Form(default=None),
    target_col: str | None = Form(default=None),
    periods: int = Form(default=30)
):

    try:

        # Validate file type
        filename = file.filename or ""
        extension = Path(filename).suffix.lower()

        if extension not in [".csv", ".xlsx", ".xls"]:
            raise HTTPException(
                status_code=400,
                detail="Only CSV and Excel files are supported."
            )

        if periods < 1 or periods > 365:
            raise HTTPException(
                status_code=400,
                detail="Forecast periods must be between 1 and 365."
            )

        # Read uploaded dataset
        if extension == ".csv":
            df = pd.read_csv(file.file)
        else:
            df = pd.read_excel(file.file)

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="Uploaded dataset is empty."
            )

        print("\nDataset received through API")
        print("Filename:", filename)
        print("Shape:", df.shape)

        # Run existing forecasting engine
        results = run_automated_forecasting_engine(
            df=df,
            date_col=date_col,
            target_col=target_col,
            periods=periods,
            missing_strategy="interpolate",
            outlier_strategy="keep",
            train_ratio=0.80,
            output_dir="Data/Processed"
        )

        # ==========================================
        # GET CLEANING DETAILS
        # ==========================================

        cleaning_details = results["cleaning_details"]

        cleaned_missing_values = cleaning_details.get(
            "missing_values_after_cleaning"
        )

        cleaned_outliers = cleaning_details.get(
            "outliers_after_cleaning"
        )

        # ==========================================
        # PREPARE MODEL COMPARISON RESPONSE
        # ==========================================

        comparison_df = results["model_comparison"].copy()

        if "Model" not in comparison_df.columns:
            comparison_df = (
                comparison_df
                .rename_axis("Model")
                .reset_index()
            )

        comparison_records = json.loads(
            comparison_df.to_json(orient="records")
        )

        # ==========================================
        # PREPARE FORECAST RESPONSE
        # ==========================================

        forecast_df = results["forecast"].copy()

        forecast_df["Date"] = pd.to_datetime(
            forecast_df["Date"]
        ).dt.strftime("%Y-%m-%d")

        forecast_records = json.loads(
            forecast_df.to_json(orient="records")
        )

        # ==========================================
        # CONVERT BEST MODEL TO JSON-FRIENDLY FORMAT
        # ==========================================

        best_model_result = results["best_model"]

        if isinstance(best_model_result, dict):

            best_model_response = [
                {
                    "group": list(group_values),
                    "target": target_name,
                    "model": model_name
                }
                for (group_values, target_name), model_name
                in best_model_result.items()
            ]

        else:
            best_model_response = best_model_result

        # ==========================================
        # PREPARE FINAL RESPONSE
        # ==========================================

        response = {
            "status": "success",
            "filename": filename,
            "dataset_records": len(df),

            "date_column": results["date_column"],
            "target_column": results["target_column"],
            "forecast_periods": periods,

            "best_model": best_model_response,
            "forecasting_ready": cleaning_details["forecasting_ready"],
            "frequency": cleaning_details["frequency"],

            # Cleaning quality metrics
            "original_missing_values": cleaning_details.get(
                "original_missing_values"
            ),
            "missing_values_before_imputation": cleaning_details.get(
                "missing_values_before_imputation"
            ),
            "missing_values_after_imputation": cleaning_details.get(
                "missing_values_after_imputation"
            ),
            "cleaned_missing_values": cleaned_missing_values,
            "cleaned_outliers": cleaned_outliers,

            "duplicate_rows_detected": cleaning_details.get(
                "duplicate_rows_detected"
            ),
            "duplicate_dates_detected": cleaning_details.get(
                "duplicate_dates_detected"
            ),
            "missing_dates_detected": cleaning_details.get(
                "missing_dates_detected"
            ),

            "model_comparison": comparison_records,
            "forecast": forecast_records,

            "output_files": {
                "cleaned_data": "Data/Processed/cleaned_dataset.csv",
                "quality_report": "Data/Processed/data_quality_report.txt",
                "model_comparison": "Data/Processed/model_comparison_results.csv",
                "forecast": "Data/Processed/forecast_results.csv"
            }
        }

        return response

    except HTTPException:
        raise

    except Exception as error:
        print("Forecasting API Error:", str(error))
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        file.file.close()
