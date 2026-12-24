
import pandas as pd


def is_administrative_event(filters):
    """Identify administrative academic calendar entries."""

    if not isinstance(filters, dict):
        return False

    topics = {
        topic["name"]
        for topic in filters.get("event_topic", [])
        if "name" in topic
    }

    event_types = filters.get("event_types", [])

    target_audience = filters.get(
        "event_target_audience", []
    )

    return (
        topics == {"Academic Calendar"}
        and not event_types
        and not target_audience
    )


def filter_suitable_events(events, occurrences):
    """Filter unsuitable events and their associated occurrences."""

    required_columns = {
        "id", "status", "private", "filters"
    }

    missing_columns = required_columns - set(events.columns)

    if missing_columns:
        raise ValueError(
            f"Missing event columns: {missing_columns}"
        )

    # Identify live events
    live_mask = events["status"].eq("live").fillna(False)

    # Identify public events
    public_mask = events["private"].eq(False).fillna(False)

    # Identify administrative announcements
    administrative_mask = events["filters"].apply(
        is_administrative_event
    )

    # Combine eligibility conditions
    suitable_mask = (
        live_mask
        & public_mask
        & ~administrative_mask
    )

    # Filter parent events
    suitable_events = events.loc[
        suitable_mask
    ].copy().reset_index(drop=True)

    # Filter associated occurrences
    suitable_occurrences = occurrences.loc[
        occurrences["event_id"].isin(
            suitable_events["id"]
        )
    ].copy().reset_index(drop=True)

    return suitable_events, suitable_occurrences
