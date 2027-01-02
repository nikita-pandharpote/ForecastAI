
import logging
import os
import traceback
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.automated_forecasting_engine import (
    run_automated_forecasting_engine
)

# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Automated Forecasting Engine API",
    description="API for automated time-series forecasting",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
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
    chronos_setting = os.getenv(
        "FORECASTAI_ENABLE_CHRONOS",
        "NOT_SET"
    )

    return {
        "status": "healthy",
        "chronos_env_value": chronos_setting,
        "chronos_enabled": chronos_setting.lower()
        in ("true", "1", "yes")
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

        logger.info("Receiving dataset: %s", filename)

        if extension == ".csv":
            df = pd.read_csv(file.file)
        else:
            df = pd.read_excel(file.file)

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="Uploaded dataset is empty."
            )

        logger.info("Dataset shape: %s", df.shape)
        logger.info("Starting forecasting pipeline.")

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

        cleaning_details = results["cleaning_details"]

        comparison_df = results["model_comparison"].copy()

        if "Model" not in comparison_df.columns:
            comparison_df = (
                comparison_df
                .rename_axis("Model")
                .reset_index()
            )

        comparison_records = comparison_df.to_dict(
            orient="records"
        )

        forecast_df = results["forecast"].copy()

        forecast_df["Date"] = pd.to_datetime(
            forecast_df["Date"]
        ).dt.strftime("%Y-%m-%d")

        forecast_records = forecast_df.to_dict(
            orient="records"
        )

        best_model_result = results["best_model"]

        if isinstance(best_model_result, dict):
            best_model_response = [
                {
                    "group": (
                        list(group_values)
                        if isinstance(group_values, tuple)
                        else [group_values]
                    ),
                    "target": target_name,
                    "model": model_name
                }
                for (group_values, target_name), model_name
                in best_model_result.items()
            ]
        else:
            best_model_response = best_model_result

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

            "original_missing_values": cleaning_details.get(
                "original_missing_values"
            ),
            "missing_values_before_imputation": cleaning_details.get(
                "missing_values_before_imputation"
            ),
            "missing_values_after_imputation": cleaning_details.get(
                "missing_values_after_imputation"
            ),
            "cleaned_missing_values": cleaning_details.get(
                "missing_values_after_cleaning"
            ),
            "cleaned_outliers": cleaning_details.get(
                "outliers_after_cleaning"
            ),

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

        logger.info("Forecast completed successfully.")

        return response

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Forecasting API failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Forecasting failed: {type(error).__name__}: {str(error)}"
        )

    finally:
        await_close = getattr(file.file, "close", None)
        if await_close:
            await_close()
