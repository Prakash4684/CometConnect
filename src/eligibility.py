
import pandas as pd


def get_eligible_occurrences(
    occurrences,
    now=None,
    days=30
):
    """Return upcoming and ongoing event occurrences."""

    if days < 1:
        raise ValueError("Recommendation window must be positive.")

    # Establish the reference time
    if now is None:
        now = pd.Timestamp.now(tz="UTC")

    else:
        now = pd.Timestamp(now)

        if now.tzinfo is None:
            raise ValueError("Reference time must be timezone-aware.")

        now = now.tz_convert("UTC")

    # Define the recommendation window
    window_end = now + pd.Timedelta(days=days)

    # Occurrences beginning within the window
    within_window = occurrences["start"] < window_end

    # Occurrences with a known effective end
    known_end = occurrences["effective_end"].notna()

    # Occurrences that have not ended
    not_ended = (
        known_end
        & (occurrences["effective_end"] > now)
    )

    # Timed occurrences with unknown durations
    upcoming_unknown_end = (
        ~known_end
        & (occurrences["start"] >= now)
    )

    # Combine eligibility conditions
    eligible_mask = (
        within_window
        & (not_ended | upcoming_unknown_end)
    )

    eligible_occurrences = (
        occurrences.loc[eligible_mask]
        .copy()
        .sort_values("start")
        .reset_index(drop=True)
    )

    return eligible_occurrences
