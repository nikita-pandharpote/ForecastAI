import pandas as pd


def detect_frequency(df, min_coverage=0.60):

    dates = pd.DatetimeIndex(df.index).dropna().sort_values()
    dates = dates.unique()

    if len(dates) < 3:
        raise ValueError("At least 3 unique dates are required.")

    # Daily and business-day frequencies
    candidates = ["D", "B"]

    # All weekly start days
    weekdays = [
        "MON", "TUE", "WED", "THU",
        "FRI", "SAT", "SUN"
    ]

    candidates.extend([f"W-{day}" for day in weekdays])

    # Calendar frequencies
    candidates.extend([
        "MS", "ME",
        "QS", "QE",
        "YS", "YE"
    ])

    matches = []

    for freq in candidates:

        try:
            expected_dates = pd.date_range(
                start=dates[0],
                end=dates[-1],
                freq=freq
            )

            if len(expected_dates) == 0:
                continue

            if not dates.isin(expected_dates).all():
                continue

            coverage = len(dates) / len(expected_dates)

            if coverage >= min_coverage:

                matches.append({
                    "frequency": freq,
                    "coverage": coverage,
                    "expected_count": len(expected_dates)
                })

        except (ValueError, TypeError):
            continue

    if not matches:
        print("\nFrequency could not be identified confidently.")
        return None

    # Prefer the most specific matching frequency
    matches.sort(
        key=lambda x: (
            x["coverage"],
            x["expected_count"] == len(dates)
        ),
        reverse=True
    )

    best_match = matches[0]

    print("\nFrequency Detection Results")
    print("--------------------------")
    print("Detected Frequency:", best_match["frequency"])
    print("Coverage:", round(best_match["coverage"] * 100, 2), "%")

    return best_match["frequency"]