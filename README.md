# ForecastAI – Automated Time Series Forecasting Engine

ForecastAI is an automated time series forecasting platform that simplifies data preparation, model selection, comparison, and future forecasting.

Users can upload CSV or Excel datasets and generate forecasts through an interactive Streamlit dashboard powered by a FastAPI backend.

## Key Features

- Automatic date, target, and group column detection.
- Automated data cleaning and preprocessing.
- Missing-value and outlier detection and handling.
- Data quality reporting.
- Support for multiple target variables and groups.
- Automatic time-series frequency detection.
- Multiple forecasting models.
- Automated model comparison and best-model selection.
- Future forecasting for customizable horizons.
- Interactive dashboard with forecast visualizations.
- CSV forecast results download.

## Supported Forecasting Models

- Naive
- Moving Average
- Drift
- Simple Exponential Smoothing
- ARIMA
- Prophet
- Holt-Winters
- Linear Regression
- Random Forest
- Decision Tree
- Chronos

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Statistical Forecasting | Statsmodels, Prophet |
| Foundation Model | Amazon Chronos |
| Backend | FastAPI |
| Frontend | Streamlit |
| Visualization | Altair, Matplotlib |

## Project Structure

```text
ForecastAI/
│
├── backend/
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── src/
│   ├── column_detection.py
│   ├── cleaning_pipeline.py
│   ├── forecasting_pipeline.py
│   └── model_comparison.py
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ForecastAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the FastAPI backend

```bash
python -m uvicorn backend.main:app --reload
```

Backend URL:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 6. Start the Streamlit frontend

Open another terminal:

```bash
streamlit run frontend/app.py
```

Dashboard URL:

`http://localhost:8501`

## Application Workflow

1. Upload a CSV or Excel dataset.
2. Automatically detect date, target, and group columns.
3. Clean and preprocess the dataset.
4. Generate a data quality report.
5. Compare eligible forecasting models.
6. Select the best-performing model.
7. Generate future forecasts.
8. Visualize and download forecast results.

## Project Goal

The goal of ForecastAI is to make time series forecasting easier by automating data preparation, model selection, evaluation, and prediction through a single platform.

---

**ForecastAI – Automated Forecasting Made Simple.**