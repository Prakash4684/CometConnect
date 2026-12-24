
import logging
import time

from pathlib import Path

from src.data_collection import collect_events

from src.preprocessing import (
    preprocess_events,
    preprocess_occurrences
)

from src.event_filtering import filter_suitable_events

from src.embedding_pipeline import (
    load_embedding_model,
    generate_event_embeddings
)

from src.artifact_store import publish_artifacts


# Production configuration
PROJECT_ROOT = Path(__file__).resolve().parent

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

COLLECTION_DAYS = 30

OFFLINE_CPU_THREADS = 8


logger = logging.getLogger(__name__)


def refresh_data(
    days=COLLECTION_DAYS,
    cpu_threads=OFFLINE_CPU_THREADS,
    artifact_dir=ARTIFACT_DIR
):
    """Execute the complete production data refresh."""

    start_time = time.perf_counter()

    logger.info("Starting production data refresh.")

    # Stage 1: Collect raw data
    raw_events, raw_occurrences = collect_events(
        days=days
    )

    logger.info(
        "Collected %d parent events and %d occurrences.",
        len(raw_events),
        len(raw_occurrences)
    )

    # Stage 2: Preprocess collected data
    processed_events = preprocess_events(raw_events)

    processed_occurrences = preprocess_occurrences(
        raw_occurrences
    )

    logger.info(
        "Preprocessed %d parent events and %d occurrences.",
        len(processed_events),
        len(processed_occurrences)
    )

    # Stage 3: Filter unsuitable events
    suitable_events, suitable_occurrences = (
        filter_suitable_events(
            processed_events,
            processed_occurrences
        )
    )

    logger.info(
        "Retained %d suitable events and %d occurrences.",
        len(suitable_events),
        len(suitable_occurrences)
    )

    if suitable_events.empty:
        raise ValueError("No suitable events available.")

    if suitable_occurrences.empty:
        raise ValueError("No suitable occurrences available.")

    # Stage 4: Load model and generate embeddings
    embedding_model = load_embedding_model(
        device="cpu",
        cpu_threads=cpu_threads
    )

    event_embeddings = generate_event_embeddings(
        suitable_events,
        embedding_model
    )

    logger.info(
        "Generated embedding matrix with shape %s.",
        event_embeddings.shape
    )

    # Stage 5: Publish validated artifacts
    published_snapshot = publish_artifacts(
        suitable_events,
        suitable_occurrences,
        event_embeddings,
        artifact_dir=artifact_dir
    )

    elapsed_time = time.perf_counter() - start_time

    logger.info(
        "Published snapshot: %s",
        published_snapshot["snapshot_id"]
    )

    logger.info(
        "Data refresh completed in %.2f seconds.",
        elapsed_time
    )

    return published_snapshot


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    try:

        refresh_data()

    except Exception:

        logger.exception("Production data refresh failed.")

        raise SystemExit(1)
