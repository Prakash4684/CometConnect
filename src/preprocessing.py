
import ast
import pandas as pd

from src.data_collection import EVENT_COLUMNS


def tags_to_text(value):
    """Convert event tags into a single text string."""

    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value

    if isinstance(value, list):
        return " ".join(str(tag) for tag in value)

    if pd.isna(value):
        return ""

    return str(value)


def preprocess_events(raw_events):
    """Clean event data and construct semantic text features."""

    missing_columns = set(EVENT_COLUMNS) - set(raw_events.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    df = raw_events.copy()

    # Remove events with missing identifiers or titles
    df = df.dropna(subset=["id", "title"])

    # Preserve event identifiers
    df["id"] = df["id"].astype(str)

    # Handle missing information
    df["description_text"] = df["description_text"].fillna("")
    df["location_name"] = df["location_name"].fillna("Not specified")

    # Remove duplicate events
    df = df.drop_duplicates(subset=["id"])

    # Convert event dates
    df["first_date"] = pd.to_datetime(
        df["first_date"], errors="coerce"
    )

    df["last_date"] = pd.to_datetime(
        df["last_date"], errors="coerce"
    )

    # Extract calendar features
    df["Weekday"] = df["first_date"].dt.day_name()
    df["Month"] = df["first_date"].dt.month_name()

    # Convert tags into text
    df["tags_text"] = df["tags"].apply(tags_to_text)

    # Construct semantic text feature
    df["combined_feature"] = (
        df["title"] + " " +
        df["description_text"] + " " +
        df["tags_text"]
    ).str.strip()

    return df.reset_index(drop=True)


CAMPUS_TIMEZONE = "America/Chicago"


def preprocess_occurrences(raw_occurrences):
    """Standardize and validate event occurrence information."""

    required_columns = {
        "instance_id",
        "event_id",
        "start",
        "end",
        "all_day"
    }

    missing_columns = (
        required_columns - set(raw_occurrences.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing occurrence columns: {missing_columns}"
        )

    df = raw_occurrences.copy()

    # Remove records without valid identifiers
    df = df.dropna(
        subset=["instance_id", "event_id"]
    )

    df["instance_id"] = df["instance_id"].astype(str)
    df["event_id"] = df["event_id"].astype(str)

    df = df.drop_duplicates(subset=["instance_id"])

    # Identify genuinely missing end timestamps
    missing_end = (
        df["end"].isna()
        | df["end"].astype(str).str.strip().eq("")
    )

    # Standardize timestamps to UTC
    df["start"] = pd.to_datetime(
        df["start"],
        format="ISO8601",
        errors="coerce",
        utc=True
    )

    df["end"] = pd.to_datetime(
        df["end"],
        format="ISO8601",
        errors="coerce",
        utc=True
    )

    # Identify valid scheduling records
    valid_start = df["start"].notna()

    valid_end = (
        missing_end
        | (
            df["end"].notna()
            & (df["end"] >= df["start"])
        )
    )

    valid_all_day = df["all_day"].isin([True, False])

    df = df.loc[
        valid_start & valid_end & valid_all_day
    ].copy()

    # Preserve original end timestamps
    df["effective_end"] = df["end"].copy()

    # Identify all-day occurrences without end times
    all_day_missing_end = (
        df["all_day"].eq(True)
        & df["end"].isna()
    )

    # Calculate the next local calendar midnight
    local_starts = (
        df.loc[all_day_missing_end, "start"]
        .dt.tz_convert(CAMPUS_TIMEZONE)
    )

    next_midnight = (
        local_starts.dt.normalize()
        + pd.DateOffset(days=1)
    )

    df.loc[
        all_day_missing_end,
        "effective_end"
    ] = next_midnight.dt.tz_convert("UTC")

    return df.reset_index(drop=True)
