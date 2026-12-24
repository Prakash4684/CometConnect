import numpy as np
import pandas as pd

from src.embedding_pipeline import EMBEDDING_DIMENSION
from src.eligibility import get_eligible_occurrences

MIN_SIMILARITY = 0.200


def recommend_events(
    interests,
    events,
    event_embeddings,
    model,
    top_k=5,
    min_similarity=None
):

    if isinstance(interests, str):
        interests = [interests]

    interests = [
        interest.strip()
        for interest in interests
        if interest.strip()
    ]

    if not interests:
        raise ValueError(
            "At least one interest is required."
        )

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    if min_similarity is not None:
        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError(
                "Similarity threshold must be between -1 and 1."
            )

    if events.empty:
        raise ValueError("No events available.")

    if event_embeddings.shape != (
        len(events), EMBEDDING_DIMENSION
    ):
        raise ValueError(
            "Event and embedding shapes do not match."
        )

    query = " ".join(interests)

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )[0]

    scores = event_embeddings @ query_embedding

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    if min_similarity is not None:

        ranked_indices = ranked_indices[
            scores[ranked_indices] >= min_similarity
        ]

    top_indices = ranked_indices[:top_k]

    recommendations = events.iloc[top_indices].copy()

    recommendations["similarity_score"] = scores[top_indices]

    recommendations.insert(
        0,
        "rank",
        np.arange(1, len(top_indices) + 1)
    )

    return recommendations.reset_index(drop=True)

from src.eligibility import get_eligible_occurrences


def recommend_eligible_events(
    interests,
    events,
    occurrences,
    event_embeddings,
    model,
    top_k=5,
    now=None,
    days=30,
    min_similarity=MIN_SIMILARITY
):
    """Recommend semantically relevant and temporally eligible events."""

    if top_k < 1:
        raise ValueError("top_k must be positive.")

    if event_embeddings.shape != (
        len(events), EMBEDDING_DIMENSION
    ):
        raise ValueError("Event and embedding shapes do not match.")

    if not events["id"].is_unique:
        raise ValueError("Duplicate parent event IDs.")

    # Identify eligible occurrences
    eligible_occurrences = get_eligible_occurrences(
        occurrences,
        now=now,
        days=days
    )

    # Identify eligible parent event IDs
    eligible_event_ids = (
        eligible_occurrences["event_id"].unique()
    )

    # Construct a shared Boolean mask
    eligible_mask = (
        events["id"]
        .isin(eligible_event_ids)
        .to_numpy()
    )

    # Apply the same mask to events and embeddings
    eligible_events = (
        events.loc[eligible_mask]
        .copy()
        .reset_index(drop=True)
    )

    eligible_embeddings = event_embeddings[
        eligible_mask
    ]

    # Handle situations with no eligible events
    if eligible_events.empty:
        return eligible_events.assign(
            rank=pd.Series(dtype="int64"),
            similarity_score=pd.Series(dtype="float32"),
            instance_id=pd.Series(dtype="str"),
            start=pd.Series(dtype="datetime64[ns, UTC]"),
            end=pd.Series(dtype="datetime64[ns, UTC]"),
            all_day=pd.Series(dtype="bool"),
            effective_end=pd.Series(dtype="datetime64[ns, UTC]")
        )

    # Generate semantic recommendations
    recommendations = recommend_events(
        interests=interests,
        events=eligible_events,
        event_embeddings=eligible_embeddings,
        model=model,
        top_k=top_k,
        min_similarity=min_similarity
    )

    # Select the earliest eligible occurrence per event
    next_occurrences = (
        eligible_occurrences
        .sort_values(["start", "instance_id"])
        .drop_duplicates(subset=["event_id"])
    )

    # Attach scheduling information
    recommendations = recommendations.merge(
        next_occurrences,
        left_on="id",
        right_on="event_id",
        how="left",
        validate="one_to_one"
    )

    recommendations = recommendations.drop(
        columns=["event_id"]
    )

    return (
        recommendations
        .sort_values("rank")
        .reset_index(drop=True)
    )
