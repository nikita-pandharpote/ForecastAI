import os
import ast
import sys
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.column_detection import detect_columns


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Automated Forecasting Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# BACKEND API CONFIGURATION
# ==========================================

try:
    API_URL = st.secrets["FORECAST_API_URL"]
except Exception:
    API_URL = os.getenv(
        "FORECAST_API_URL",
        "http://127.0.0.1:8000/forecast"
    )
HORIZON_OPTIONS = [7, 15, 30, 60, 90, 180, 365]
FORECAST_SKIP_COLUMNS = {"Date", "Predicted", "Best_Model", "Lower", "Upper", "lower", "upper"}


# ==========================================
# THEME
# ==========================================


def inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --ink: #172B4D;
            --muted: #64748B;
            --line: #DCE5F2;
            --card: #FFFFFF;
            --page: #F4F7FC;

            --blue: #2563EB;
            --blue-dark: #1D4ED8;
            --blue-soft: #EAF1FF;
            --navy: #142B52;

            --amber: #B45309;
            --amber-soft: #FEF3E2;
        }

        /* Main application */
        .stApp {
            background: var(--page);
            color: var(--ink);
            font-family: 'Inter', sans-serif;
            font-size: 17px;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        .block-container {
            max-width: 100% !important;
            padding: 3.5rem 2rem 2rem !important;
        }

        /* General typography */
        .stApp p,
        .stApp label,
        .stApp li,
        .stApp span,
        .stApp div {
            font-family: 'Inter', sans-serif;
        }

        .stApp p {
            font-size: 16px;
        }

        .stApp h1 {
            font-size: 2.5rem !important;
            font-weight: 800 !important;
        }

        .stApp h2 {
            font-size: 2rem !important;
            font-weight: 700 !important;
        }

        .stApp h3 {
            font-size: 1.5rem !important;
            font-weight: 700 !important;
        }

        .stApp h4 {
            font-size: 1.25rem !important;
            font-weight: 700 !important;
        }

        .stApp label {
            font-size: 16px !important;
            font-weight: 600 !important;
            color: var(--ink);
        }

        /* ForecastAI brand header */
        .hero {
            background: linear-gradient(120deg, #142B52 0%, #1D4ED8 65%, #3B82F6 100%);
            border-radius: 14px;
            padding: 2rem 2.2rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.16);
        }

        .stApp .hero h1 {
            color: #FFFFFF;
            font-size: 2.8rem !important;
            font-weight: 800 !important;
            letter-spacing: -1.5px;
            margin: 0;
            padding: 0;
        }

        .stApp .hero p {
            color: #DBEAFE;
            margin: .5rem 0 0;
            font-size: 1.5rem !important;
        }

        /* Upload area */
        [data-testid="stFileUploaderDropzone"] {
            background: var(--blue-soft) !important;
            border: 2px dashed var(--blue) !important;
            border-radius: 12px;
        }

        [data-testid="stFileUploader"] section * {
            color: var(--ink);
            font-size: 15px;
        }

        [data-testid="stFileUploader"] button {
            background: var(--blue) !important;
            border-color: var(--blue) !important;
        }

        [data-testid="stFileUploader"] button,
        [data-testid="stFileUploader"] button * {
            color: #FFFFFF !important;
        }

        /* Dataset information */
        .dataset-strip,
        .workflow {
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 1.3rem 1.5rem;
            box-shadow: 0 2px 8px rgba(23, 43, 77, 0.04);
        }

        .dataset-strip {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 1rem;
            margin: .7rem 0;
        }

        .strip-side {
            text-align: right;
        }

        .strip-label,
        .status-pill {
            display: inline-block;
            border-radius: 6px;
            padding: .3rem .7rem;
            font-weight: 700;
            font-size: .9rem;
        }

        .strip-label,
        .status-wait,
        .status-ok {
            background: var(--blue-soft);
            color: var(--blue-dark);
        }

        .status-bad {
            background: var(--amber-soft);
            color: var(--amber);
        }

        .strip-title {
            font-size: 1.2rem;
            font-weight: 700;
            margin: .4rem 0 0;
            color: var(--ink);
        }

        .stApp .side-copy,
        .stApp .section-note {
            color: var(--muted);
            margin: 0;
            font-size: 15px;
        }

        .section-kicker {
            font-weight: 700;
            margin: 0;
            color: var(--blue-dark);
        }

        .section-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1rem;
        }

        /* Dashboard cards */
        .card-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(min(100%, 210px), 230px));
            gap: 1.2rem;
            margin: .6rem 0 1.3rem;
        }

        .square-card {
            aspect-ratio: 1/1;
            background: var(--card);
            border: 1px solid var(--line);
            border-top: 5px solid var(--blue);
            border-radius: 10px;
            padding: 1.2rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-sizing: border-box;
            overflow: auto;
            box-shadow: 0 3px 10px rgba(23, 43, 77, 0.05);
        }

        .square-card p {
            margin: 0;
            overflow-wrap: anywhere;
        }

        .stApp .card-label {
            font-weight: 700;
            font-size: 1.05rem !important;
            color: var(--ink);
        }

        .stApp .card-value {
            font-weight: 800;
            font-size: 2rem !important;
            line-height: 1.2;
            color: var(--blue-dark);
        }

        .stApp .card-note {
            font-size: .95rem !important;
            color: var(--muted);
            line-height: 1.4;
        }

        .outlook-card {
            width: 100%;
            max-width: 340px;
        }

        /* Buttons */
        .stButton button,
        .stDownloadButton button {
            border-radius: 8px;
            font-weight: 700;
            font-size: 16px;
            padding: .55rem 1rem;
        }

        .stButton button[kind="primary"] {
            background: var(--blue) !important;
            border-color: var(--blue) !important;
        }

        .stButton button[kind="primary"] * {
            color: #FFFFFF !important;
        }

        .stButton button[kind="primary"]:hover {
            background: var(--blue-dark) !important;
            border-color: var(--blue-dark) !important;
        }

        /* Inputs and dropdowns */
        .stSelectbox div[data-baseweb="select"] {
            font-size: 16px;
        }

        .stSelectbox div[data-baseweb="select"] > div {
            border-color: var(--line);
            border-radius: 8px;
        }

        /* Charts */
        [data-testid="stVegaLiteChart"] {
            background: #FFFFFF;
            border-radius: 10px;
            padding: .5rem;
        }

        /* Tables */
        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 8px;
        }

        /* Mobile */
        @media(max-width:700px) {
            .block-container {
                padding: 3.5rem .8rem 2rem !important;
            }

            .strip-side {
                text-align: left;
            }

            .stApp .hero h1 {
                font-size: 3.2rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )




def apply_light_theme():
    """Apply a consistent blue and white dashboard theme."""

    theme = {
        "theme.base": "light",
        "theme.primaryColor": "#2563EB",
        "theme.backgroundColor": "#F4F7FC",
        "theme.secondaryBackgroundColor": "#EAF1FF",
        "theme.textColor": "#172B4D",
    }

    if any(st.get_option(key) != value for key, value in theme.items()):
        for key, value in theme.items():
            st._config.set_option(key, value)
        st.rerun()



def square_card(label, value, note, extra=""):
    return (
        f'<article class="square-card {extra}"><p class="card-label">{esc(label)}</p>'
        f'<p class="card-value">{esc(value)}</p><p class="card-note">{esc(note)}</p></article>'
    )


def render_cards(items):
    cards = "".join(square_card(*item) for item in items)
    show_html(f'<div class="card-grid">{cards}</div>')


def show_html(markup):
    flat = " ".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


# ==========================================
# FORMATTING
# ==========================================

def esc(value):
    if value is None:
        return ""
    return escape(str(value))


def display_target(value):
    if isinstance(value, (list, tuple)):
        names = [str(item) for item in value if item is not None]
        return ", ".join(names) if names else None
    if value is None:
        return None
    return str(value)


def format_count(value):
    number = as_int(value)
    if number is None:
        return "—"
    return f"{number:,}"


def format_measure(value):
    number = as_float(value)
    if number is None:
        return "—"
    if abs(number) >= 100 and abs(number - round(number)) < 1e-6:
        return f"{number:,.0f}"
    return f"{number:,.2f}"


def as_int(value):
    number = as_float(value)
    if number is None:
        return None
    return int(round(number))


def as_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def frequency_label(frequency):
    if frequency is None:
        return "Unknown"
    text = str(frequency).strip()
    if text == "" or text.lower() == "none":
        return "Unknown"
    key = text.upper()
    labels = {
        "D": "Daily",
        "B": "Business day",
        "W": "Weekly",
        "MS": "Monthly",
        "ME": "Monthly",
        "M": "Monthly",
        "QS": "Quarterly",
        "QE": "Quarterly",
        "Q": "Quarterly",
        "YS": "Yearly",
        "YE": "Yearly",
        "Y": "Yearly",
        "A": "Yearly",
        "H": "Hourly",
    }
    if key in labels:
        return labels[key]
    if key.startswith("W-"):
        return "Weekly"
    return text


def horizon_text(periods, frequency):
    count = as_int(periods)
    if count is None:
        return "—"
    if frequency_label(frequency) == "Daily":
        unit = "day" if count == 1 else "days"
        return f"{count} {unit}"
    unit = "period" if count == 1 else "periods"
    return f"{count} {unit}"


def format_day(value):
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%b %d, %Y")


def date_span(frame):
    if frame is None or frame.empty or "Date" not in frame.columns:
        return None
    dates = pd.to_datetime(frame["Date"], errors="coerce").dropna()
    if dates.empty:
        return None
    start = format_day(dates.min())
    end = format_day(dates.max())
    if start is None or end is None:
        return None
    if start == end:
        return start
    return f"{start} – {end}"


# ==========================================
# RESPONSE PARSING
# ==========================================

def normalize_group(value):
    if value is None:
        return None
    try:
        if not isinstance(value, (list, tuple, str)) and pd.isna(value):
            return None
    except TypeError:
        pass
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        return tuple(str(item) for item in value)
    text = str(value).strip()
    if text == "":
        return None
    if text[0] in "[(" and text[-1] in "])":
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError, MemoryError):
            parsed = None
        if isinstance(parsed, (list, tuple)):
            return tuple(str(item) for item in parsed)
    return (text,)


def parse_winners(best_model):
    if isinstance(best_model, list):
        winners = []
        for item in best_model:
            if isinstance(item, dict):
                winners.append(
                    {
                        "group": item.get("group"),
                        "target": item.get("target"),
                        "model": item.get("model"),
                    }
                )
            else:
                winners.append(
                    {"group": None, "target": None, "model": item}
                )
        return winners
    if isinstance(best_model, dict):
        return [
            {
                "group": best_model.get("group"),
                "target": best_model.get("target"),
                "model": best_model.get("model", best_model),
            }
        ]
    if best_model is None:
        return []
    return [{"group": None, "target": None, "model": best_model}]


def normalize_comparison(records):
    if not isinstance(records, list) or len(records) == 0:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    rename = {}
    for column in frame.columns:
        key = str(column).strip().lower()
        if key in {"model", "mae", "rmse", "mape", "group", "target"}:
            rename[column] = key.capitalize() if key != "mae" else "MAE"
            if key == "rmse":
                rename[column] = "RMSE"
            elif key == "mape":
                rename[column] = "MAPE"
            elif key == "model":
                rename[column] = "Model"
            elif key == "group":
                rename[column] = "Group"
            elif key == "target":
                rename[column] = "Target"
    frame = frame.rename(columns=rename)
    if "Model" not in frame.columns:
        frame = frame.reset_index(drop=False).rename(columns={"index": "Model"})
    for column in ("MAE", "RMSE", "MAPE"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "MAPE" in frame.columns:
        frame = frame.sort_values("MAPE", ascending=True, na_position="last")
    return frame.reset_index(drop=True)


def normalize_forecast(records):
    if not isinstance(records, list) or len(records) == 0:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    rename = {}
    if "date" in lookup:
        rename[lookup["date"]] = "Date"
    if "predicted" in lookup:
        rename[lookup["predicted"]] = "Predicted"
    if "target" in lookup:
        rename[lookup["target"]] = "Target"
    if "best_model" in lookup:
        rename[lookup["best_model"]] = "Best_Model"
    frame = frame.rename(columns=rename)
    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    if "Predicted" in frame.columns:
        frame["Predicted"] = pd.to_numeric(frame["Predicted"], errors="coerce")
    return frame


def row_is_best(row, winners):
    model = str(row.get("Model", ""))
    group = normalize_group(row.get("Group")) if "Group" in row.index else None
    target = row.get("Target") if "Target" in row.index else None
    if target is not None:
        try:
            if pd.isna(target):
                target = None
        except TypeError:
            pass
    for winner in winners:
        winner_model = winner.get("model")
        if winner_model is None or str(winner_model) != model:
            continue
        winner_group = normalize_group(winner.get("group"))
        if winner_group is not None and group is not None and winner_group != group:
            continue
        winner_target = winner.get("target")
        if (
            winner_target is not None
            and target is not None
            and str(winner_target) != str(target)
        ):
            continue
        return True
    return False


def winner_mape(comparison, winners):
    if comparison.empty or "MAPE" not in comparison.columns or not winners:
        return None, None
    best = None
    for winner in winners:
        mask = comparison.apply(lambda row: row_is_best(row, [winner]), axis=1)
        matched = comparison.loc[mask, "MAPE"].dropna()
        if matched.empty:
            continue
        mape = float(matched.min())
        if best is None or mape < best[0]:
            best = (mape, winner)
    if best is None:
        return None, None
    return best


def display_group(value):
    normalized = normalize_group(value)
    if not normalized:
        return None
    return ", ".join(normalized)


def accuracy_display(mape, winner=None, grouped=False):
    if mape is None or pd.isna(mape):
        return "Model accuracy", "—", "Holdout MAPE unavailable"
    mape_value = float(mape)
    if grouped and winner:
        detail = " · ".join(
            part
            for part in (
                None if winner.get("model") is None else str(winner.get("model")),
                display_target(winner.get("target")),
                display_group(winner.get("group")),
            )
            if part
        )
        note = f"Best holdout MAPE {mape_value:.2f}%"
        if detail:
            note = f"{note} · {detail}"
    else:
        note = None
    if 0 <= mape_value <= 100:
        accuracy = 100 - mape_value
        return (
            "Model accuracy",
            f"{accuracy:.2f}%",
            note or f"Based on {mape_value:.2f}% holdout MAPE",
        )
    return "Holdout MAPE", f"{mape_value:.2f}%", note or "Selected model holdout MAPE"


def status_view(results):
    if not isinstance(results, dict):
        return "Awaiting forecast", "status-wait"
    status = results.get("status")
    ready = results.get("forecasting_ready")
    if status == "success" and ready is True:
        return "Model ready", "status-ok"
    if status == "success" and ready is False:
        return "Not ready", "status-bad"
    if status == "success":
        return "Forecast complete", "status-ok"
    return "Awaiting forecast", "status-wait"


def best_model_display(winners, comparison):
    model_count = None
    if isinstance(comparison, pd.DataFrame) and "Model" in comparison.columns:
        model_count = int(comparison["Model"].nunique(dropna=True))
    if len(winners) == 0:
        return "Selected best model", "—", "Best model unavailable"
    if len(winners) == 1:
        name = winners[0].get("model")
        label = "—" if name is None else str(name)
        if model_count:
            note = f"Lowest MAE across {model_count} models"
        else:
            note = "Lowest MAE on the holdout split"
        return "Selected best model", label, note
    return (
        "Models selected",
        format_count(len(winners)),
        "One winner per group and target",
    )


# ==========================================
# UPLOAD AND API
# ==========================================

def note_upload(uploaded_file):
    file_id = f"{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"
    if st.session_state.get("loaded_file_id") == file_id:
        return
    st.session_state["loaded_file_id"] = file_id
    st.session_state.pop("forecast_results", None)
    st.session_state.pop("date_col_select", None)
    st.session_state.pop("target_col_select", None)
    for key in list(st.session_state.keys()):
        if str(key).startswith("forecast_filter_"):
            st.session_state.pop(key, None)


def read_dataset(uploaded_file):
    uploaded_file.seek(0)
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        frame = pd.read_csv(uploaded_file)
    else:
        frame = pd.read_excel(uploaded_file)
    uploaded_file.seek(0)
    return frame


def request_forecast(uploaded_file, date_col, target_col, periods):
    with st.spinner(
        "Cleaning data, training models and generating forecasts..."
    ):
        try:
            uploaded_file.seek(0)

            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type,
                )
            }

            data = {
                "date_col": date_col,
                "target_col": target_col,
                "periods": periods,
            }

            response = requests.post(
                API_URL,
                files=files,
                data=data,
                timeout=600,
            )

            response.raise_for_status()
            payload = response.json()

            if not isinstance(payload, dict):
                st.error("Forecasting API returned an unexpected response.")
                return

            if payload.get("status") not in (None, "success"):
                detail = payload.get("detail") or payload.get("status")
                st.error(f"Forecasting failed: {detail}")
                return

            st.session_state["forecast_results"] = payload
            st.session_state["active_date_col"] = date_col
            st.session_state["active_target_col"] = target_col
            st.session_state["active_periods"] = periods

        except requests.exceptions.HTTPError as error:
            detail = str(error)
            if error.response is not None:
                try:
                    body = error.response.json()
                    detail = body.get("detail", detail)
                except Exception:
                    detail = error.response.text or detail
            st.error(f"Forecasting failed: {detail}")

        except requests.exceptions.RequestException as error:
            st.error(f"Unable to connect to forecasting API: {error}")

        except Exception as error:
            st.error(f"Forecasting failed: {error}")


# ==========================================
# SIDEBAR AND HEADER
# ==========================================
def render_header():
    show_html(
        """
        <div class="hero">
            <h1>✦ ForecastAI</h1>
            <p>Predict smarter. Plan ahead. Make data-driven decisions.</p>
        </div>
        """
    )

    return st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls"],
        key="dataset_uploader"
    )


def render_sidebar(frame, date_candidates, target_candidates, upload_error):
    """Step 2: dataset information, past data and the run button."""
    selection = {"date_col": None, "target_col": None, "periods": None, "run": False}
    if frame is None or not target_candidates:
        return selection
    with st.container(border=True):
        st.markdown("#### Dataset information")
        render_cards([
            ("Records", f"{len(frame):,}", "Rows in your file"),
            ("Columns", f"{len(frame.columns):,}", "Fields in your file"),
            ("Missing cells", f"{int(frame.isnull().sum().sum()):,}", "Before cleaning"),
        ])
        st.caption("Columns: " + ", ".join(str(col) for col in frame.columns))

        columns = list(frame.columns)
        default = date_candidates[0] if date_candidates else columns[0]
        left, right = st.columns(2)
        date_col = left.selectbox("Date column", columns, index=columns.index(default), key="date_col_select")
        target_col = right.selectbox("Target column", target_candidates, key="target_col_select")
        st.dataframe(frame.head(10), use_container_width=True)

        st.markdown("#### Past data")
        past = pd.DataFrame({
            "Date": pd.to_datetime(frame[date_col], errors="coerce"),
            "Value": pd.to_numeric(frame[target_col], errors="coerce"),
        }).dropna()
        if past.empty:
            st.info("The selected columns cannot be plotted. Check the date column.")
        else:
            past = past.groupby("Date", as_index=False)["Value"].sum().assign(Series="Actual")
            st.altair_chart(style_chart(line_layer(past).properties(height=320)), use_container_width=True, theme=None)

        h, r = st.columns([2, 1], vertical_alignment="bottom")
        periods = h.selectbox("Forecast periods", HORIZON_OPTIONS, index=0, key="horizon_periods")
        run = r.button("Run forecast", type="primary", use_container_width=True)
    return {"date_col": date_col, "target_col": target_col, "periods": periods, "run": run}


# ==========================================
# DASHBOARD SECTIONS
# ==========================================

def render_dataset_strip(results, uploaded_file, selection):
    filename = None
    date_column = selection.get("date_col")
    target_column = selection.get("target_col")
    if isinstance(results, dict):
        filename = results.get("filename") or filename
        date_column = results.get("date_column") or date_column
        target_column = results.get("target_column") or target_column
    if filename is None and uploaded_file is not None:
        filename = uploaded_file.name

    status_label, status_class = status_view(results)
    forecast = normalize_forecast(
        results.get("forecast") if isinstance(results, dict) else None
    )
    window = date_span(forecast)
    meta_bits = [
        bit
        for bit in (display_target(date_column), display_target(target_column))
        if bit
    ]
    meta = " · ".join(meta_bits) if meta_bits else "Date and target appear after you select them"

    window_html = ""
    if window:
        window_html = (
            f"<p class='side-copy'>Forecast window</p>"
            f"<p class='strip-title'>{esc(window)}</p>"
        )

    show_html(
        f"""
        <div class="dataset-strip">
            <div>
                <span class="strip-label">Active dataset</span>
                <p class="strip-title">{esc(filename or "No dataset uploaded")}</p>
                <p class="side-copy">{esc(meta)}</p>
            </div>
            <div class="strip-side">
                {window_html}
                <span class="status-pill {status_class}">{esc(status_label)}</span>
            </div>
        </div>
        """,
    )

    if not isinstance(results, dict):
        return

    mismatches = []
    result_date = results.get("date_column")
    result_target = display_target(results.get("target_column"))
    selected_target = display_target(selection.get("target_col"))
    if (
        selection.get("date_col")
        and result_date
        and str(selection["date_col"]) != str(result_date)
    ):
        mismatches.append("date column")
    if selected_target and result_target and selected_target != result_target:
        mismatches.append("target column")
    result_periods = as_int(results.get("forecast_periods"))
    selected_periods = as_int(selection.get("periods"))
    if (
        result_periods is not None
        and selected_periods is not None
        and result_periods != selected_periods
    ):
        mismatches.append("horizon")
    if mismatches:
        changed = ", ".join(mismatches)
        st.caption(f"Your {changed} changed. Run forecast to refresh these results.")


def render_kpis(results, comparison, forecast, winners):
    mape, mape_winner = winner_mape(comparison, winners)
    accuracy_label, accuracy_value, accuracy_note = accuracy_display(
        mape,
        winner=mape_winner,
        grouped=len(winners) > 1,
    )
    model_label, model_value, model_note = best_model_display(winners, comparison)
    frequency = results.get("frequency")
    span = date_span(forecast)
    horizon_note = span or frequency_label(frequency)
    cards = [
        ("Total records", format_count(results.get("dataset_records")), "Uploaded records"),
        (model_label, model_value, model_note),
        (
            "Forecast horizon",
            horizon_text(results.get("forecast_periods"), frequency),
            horizon_note,
        ),
        (accuracy_label, accuracy_value, accuracy_note),
    ]
    render_cards(cards)


def render_comparison(comparison, winners):
    st.markdown(
        """
        <div class="section-head">
            <div>
                <p class="section-kicker">Holdout errors</p>
                <h2>Model performance comparison</h2>
            </div>
            <p class="section-note">Ranked by MAPE. The engine selects the lowest MAE.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if comparison.empty:
        st.info("Model comparison is unavailable for this response.")
        return

    display = comparison.copy()
    if "Model" in display.columns and winners:
        labels = []
        highlights = []
        for _, row in display.iterrows():
            is_best = row_is_best(row, winners)
            highlights.append(is_best)
            name = row.get("Model")
            labels.append(f"{name}  ·  BEST" if is_best and name is not None else name)
        display["Model"] = labels
        display["_best"] = highlights
    else:
        display["_best"] = False

    preferred = ["Model", "Group", "Target", "MAE", "RMSE", "MAPE"]
    columns = [column for column in preferred if column in display.columns]
    columns.extend(
        column for column in display.columns if column not in columns and column != "_best"
    )
    table = display[columns]
    best_mask = display["_best"].reset_index(drop=True)
    table = table.reset_index(drop=True)

    def paint(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        mask = best_mask.reindex(data.index).fillna(False).astype(bool)
        styles.loc[mask, :] = "background-color: #EAF1FF; color: #1D4ED8;"
        return styles

    formats = {
        column: "{:,.2f}"
        for column in ("MAE", "RMSE")
        if column in table.columns
    }
    if "MAPE" in table.columns:
        formats["MAPE"] = "{:,.2f}%"

    try:
        styled = table.style.apply(paint, axis=None).format(formats, na_rep="—")
        st.dataframe(styled, use_container_width=True, hide_index=True)
    except Exception:
        st.dataframe(table, use_container_width=True, hide_index=True)



def render_quality(results, frame):
    # Values returned by the backend after cleaning
    cleaned_missing = as_int(
        results.get("cleaned_missing_values")
    )

    cleaned_outliers = as_int(
        results.get("cleaned_outliers")
    )

    # Duplicate count from original uploaded data
    duplicates = "—"
    if frame is not None:
        duplicates = f"{int(frame.duplicated().sum()):,}"

    missing = (
        "—" if cleaned_missing is None
        else f"{cleaned_missing:,}"
    )

    outliers = (
        "—" if cleaned_outliers is None
        else f"{cleaned_outliers:,}"
    )

    items = [
        ("Missing values", missing, "After cleaning"),
        ("Duplicate rows", duplicates, "Original uploaded file"),
        ("Outliers", outliers, "After cleaning"),
        (
            "Data frequency",
            frequency_label(results.get("frequency")),
            "Detected by the engine"
        ),
    ]

    st.markdown("### Data quality")
    render_cards(items)



def _plain(value):
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def apply_forecast_filters(forecast):
    columns = [
        column for column in forecast.columns if column not in FORECAST_SKIP_COLUMNS
    ]
    columns.sort(key=lambda name: (name != "Target", str(name)))
    filtered = forecast
    active = []
    choices = []
    for column in columns:
        options = [_plain(option) for option in pd.unique(filtered[column].dropna())]
        if len(options) <= 1:
            if options:
                active.append(f"{column}: {options[0]}")
            continue
        choices.append((column, options))

    if choices:
        picks = st.columns(min(len(choices), 3))
        for index, (column, options) in enumerate(choices):
            key = f"forecast_filter_{column}"
            if st.session_state.get(key) not in options:
                st.session_state.pop(key, None)
            choice = picks[index % len(picks)].selectbox(str(column), options, key=key)
            filtered = filtered[filtered[column] == choice]
            active.append(f"{column}: {choice}")
    return filtered, active


def render_outlook(filtered, results):
    target = display_target(results.get("target_column")) or "Forecast"
    valid = filtered.dropna(subset=["Predicted"]) if "Predicted" in filtered.columns else pd.DataFrame()
    total = "—"
    peak = "Peak unavailable"
    if not valid.empty:
        total = format_measure(valid["Predicted"].sum())
        peak_row = valid.loc[valid["Predicted"].idxmax()]
        if isinstance(peak_row, pd.DataFrame):
            peak_row = peak_row.iloc[0]
        peak_day = format_day(peak_row.get("Date"))
        peak_value = format_measure(peak_row.get("Predicted"))
        if peak_day:
            peak = f"Peak day · {peak_day} · {peak_value}"
        else:
            peak = f"Peak value · {peak_value}"
    count = as_int(results.get("forecast_periods"))
    if count is None:
        count = len(valid)
    cadence = frequency_label(results.get("frequency")).lower()
    if cadence == "unknown":
        basis = f"Based on {count} forecast points"
    else:
        basis = f"Based on {count} {cadence} forecasts"
    show_html(square_card(f"{target} outlook", total, f"Projected total. {peak}. {basis}.", "outlook-card"))


def line_layer(data):
    return (
        alt.Chart(data)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Value:Q", title=None, scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Series:N",
                title=None,
                scale=alt.Scale(domain=["Actual", "Predicted", "Forecast"],range=["#2563EB", "#8B5CF6", "#F59E0B"]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=["Date:T", "Series:N", alt.Tooltip("Value:Q", format=",.2f")],
        )
    )


def style_chart(chart):
    return (chart.interactive(bind_y=False)
            .properties(background="#FFFFFF", padding={"left": 12, "right": 12, "top": 12, "bottom": 12})
            .configure_axis(labelFontSize=13, titleFontSize=14, labelColor="#35504E",
                            titleColor="#35504E", gridColor="#E3EEEC", domainColor="#B7CFCB")
            .configure_legend(labelFontSize=14, labelColor="#35504E")
            .configure_view(stroke=None))


def render_holdout(results):
    st.markdown("#### Actual vs predicted")
    frame = pd.DataFrame(results.get("holdout") or [])
    frame.columns = [str(c).strip().capitalize() for c in frame.columns]
    if not {"Date", "Actual", "Predicted"} <= set(frame.columns):
        st.info("To draw this chart, return `holdout` rows (date, actual, predicted) from your API.")
        return
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    data = frame.melt("Date", ["Actual", "Predicted"], "Series", "Value")
    st.altair_chart(style_chart(line_layer(data).properties(height=300)), use_container_width=True, theme=None)


def recent_actuals(results, filtered, history):
    date_col = results.get("date_column")
    target = display_target(results.get("target_column"))
    if "Target" in filtered.columns and filtered["Target"].nunique() == 1:
        target = str(filtered["Target"].iloc[0])
    if history is None or date_col not in history.columns or target not in history.columns:
        return pd.DataFrame()
    data = history
    for column in filtered.columns:
        if column not in FORECAST_SKIP_COLUMNS and column in data.columns and filtered[column].nunique() == 1:
            data = data[data[column].astype(str) == str(filtered[column].iloc[0])]
    out = pd.DataFrame({
        "Date": pd.to_datetime(data[date_col], errors="coerce"),
        "Value": pd.to_numeric(data[target], errors="coerce"),
    }).dropna()
    out = out.groupby("Date", as_index=False)["Value"].sum().tail(60)
    out["Series"] = "Actual"
    return out


def render_forecast(results, forecast, history):
    target = display_target(results.get("target_column")) or "Forecast"
    head, action = st.columns([3.2, 1], vertical_alignment="center")
    head.markdown(f"#### {target} forecast")
    if results.get("forecast"):
        action.download_button(
            "Download CSV",
            pd.DataFrame(results["forecast"]).to_csv(index=False),
            "forecast_results.csv",
            "text/csv",
            use_container_width=True,
        )
    if forecast.empty or not {"Date", "Predicted"} <= set(forecast.columns):
        st.info("Forecast dates and predicted values are unavailable.")
        return
    filtered, active = apply_forecast_filters(forecast)
    if active:
        st.caption("Showing " + ", ".join(active))

    chart_col, outlook_col = st.columns([2.6, 1])
    with chart_col:
        future = filtered.dropna(subset=["Date", "Predicted"]).sort_values("Date")
        data = future.rename(columns={"Predicted": "Value"})[["Date", "Value"]].assign(Series="Forecast")
        actual = recent_actuals(results, filtered, history)
        if not actual.empty:
            data = pd.concat([actual, data], ignore_index=True)
        chart = line_layer(data)
        bounds = {str(c).lower(): c for c in future.columns}
        if "lower" in bounds and "upper" in bounds:
            band = alt.Chart(future).mark_area(opacity=0.18, color="#D9730D").encode(
                x="Date:T", y=alt.Y(f"{bounds['lower']}:Q"), y2=f"{bounds['upper']}:Q"
            )
            chart = band + chart
        st.altair_chart(style_chart(chart.properties(height=360)), use_container_width=True, theme=None)
    with outlook_col:
        render_outlook(filtered, results)

    st.markdown("#### Forecast values")
    st.dataframe(filtered[["Date", "Predicted"]], hide_index=True, use_container_width=True)


def render_dashboard(results, frame):
    if results.get("status") not in (None, "success"):
        st.error("The saved forecast response did not complete successfully.")
        return
    comparison = normalize_comparison(results.get("model_comparison"))
    forecast = normalize_forecast(results.get("forecast"))
    winners = parse_winners(results.get("best_model"))

    st.markdown("### Model evaluation")
    render_kpis(results, comparison, forecast, winners)
    with st.container(border=True):
        render_comparison(comparison, winners)
    if results.get("holdout"):
        with st.container(border=True):
            render_holdout(results)

    st.markdown("### Forecast")
    with st.container(border=True):
        render_forecast(results, forecast, frame)
    render_quality(results, frame)


def render_waiting_state(has_dataset):
    if has_dataset:
        st.info(
            "Choose the date column, target column, and horizon above, "
            "then run the forecast."
        )
        return
    st.markdown(
        """
        <div class="workflow">
            <p class="section-kicker">Get started</p>
            <h2 style="margin:0.2rem 0 0;">Upload a dataset to build a forecast.</h2>
            <ol>
                <li>Upload a CSV or Excel file.</li>
                <li>Preview the rows and confirm the columns.</li>
                <li>Select the date column and target column.</li>
                <li>Choose a forecast horizon.</li>
                <li>Run the forecast and compare holdout error.</li>
                <li>Review the future forecast and download the CSV.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# APP
# ==========================================

def main():
    apply_light_theme()
    inject_styles()
    uploaded_file = render_header()

    status_slot = st.empty()
    frame = None
    upload_error = None
    date_candidates = []
    target_candidates = []

    if uploaded_file is not None:
        note_upload(uploaded_file)
        try:
            frame = read_dataset(uploaded_file)
            if frame.empty:
                upload_error = "Uploaded dataset is empty."
                frame = None
            else:
                date_candidates, target_candidates = detect_columns(frame)
                if not target_candidates:
                    upload_error = "No numeric target columns detected."
        except Exception as error:
            upload_error = f"Unable to read uploaded file: {error}"
            frame = None

    selection = render_sidebar(
        frame,
        date_candidates,
        target_candidates,
        upload_error,
    )

    if upload_error:
        st.error(upload_error)

    if (
        frame is not None
        and not upload_error
        and selection["run"]
        and selection["date_col"]
        and selection["target_col"]
    ):
        request_forecast(
            uploaded_file,
            selection["date_col"],
            selection["target_col"],
            selection["periods"],
        )

    results = st.session_state.get("forecast_results")
    with status_slot.container():
        render_dataset_strip(results, uploaded_file, selection)

    if isinstance(results, dict):
        render_dashboard(results, frame)
    else:
        render_waiting_state(frame is not None)


if __name__ == "__main__":
    main()