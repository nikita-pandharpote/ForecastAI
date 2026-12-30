
import re
import warnings
import pandas as pd

DATE_WORDS = {
    "date", "datetime", "timestamp", "time",
    "day", "month", "year"
}

ID_WORDS = {
    "id", "code", "pincode", "zip",
    "phone", "mobile"
}

GROUP_WORDS = {
    "store", "item", "shop", "branch",
    "plant", "location", "region",
    "category", "product"
}


def _words(column):
    text = re.sub(
        r"([a-z])([A-Z])",
        r"\1 \2",
        str(column)
    )
    return set(
        re.split(r"[^a-z]+", text.lower())
    ) - {""}


def _to_number(values):
    if pd.api.types.is_numeric_dtype(values):
        return values

    text = (
        values.astype("string")
        .str.replace(r"[,₹$€£%\s]", "", regex=True)
    )

    return pd.to_numeric(text, errors="coerce")


def _to_date(values):
    text = values.astype("string").str.strip()

    iso = text.str.match(r"\d{4}[-/]").fillna(False).all()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        return pd.to_datetime(
            text,
            errors="coerce",
            format="mixed",
            dayfirst=not iso
        )


def detect_dataset_columns(df):

    date_columns = []
    numeric_columns = []
    categorical_columns = []

    target_candidates = []
    feature_candidates = []
    grouping_candidates = []

    for column in df.columns:

        values = df[column].dropna()

        if values.empty or pd.api.types.is_bool_dtype(df[column]):
            continue

        words = _words(column)

        # 1. Detect date columns
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            date_columns.append(column)
            continue

        # 2. Detect numeric columns
        if _to_number(values).notna().mean() >= 0.80:

            if words & {"date", "timestamp", "year"}:
                date_columns.append(column)

            else:
                numeric_columns.append(column)

                # Numeric identifier/grouping columns
                if words & (ID_WORDS | GROUP_WORDS):

                    if (
                        df[column].nunique() > 1
                        and df[column].nunique() <= 100
                    ):
                        grouping_candidates.append(column)

                else:
                    target_candidates.append(column)
                    feature_candidates.append(column)

            continue

        # 3. Detect date-like text columns
        date_ratio = _to_date(values).notna().mean()

        if date_ratio >= 0.80 or (
            words & DATE_WORDS and date_ratio >= 0.50
        ):
            date_columns.append(column)
            continue

        # 4. Detect categorical columns
        categorical_columns.append(column)

        if (
            df[column].nunique() > 1
            and df[column].nunique() <= 100
        ):
            grouping_candidates.append(column)

    return {
        "date_columns": date_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "target_candidates": target_candidates,
        "feature_candidates": feature_candidates,
        "grouping_candidates": grouping_candidates
    }


def detect_columns(df):
    """
    Backward compatibility with existing engine.

    Returns:
        date_columns, target_columns
    """

    result = detect_dataset_columns(df)

    return (
        result["date_columns"],
        result["target_candidates"]
    )
