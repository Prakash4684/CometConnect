import json
import hashlib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

from src.embedding_pipeline import MODEL_ID, EMBEDDING_DIMENSION


def file_checksum(path):
    """Calculate the SHA-256 checksum of a file."""

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_artifacts(
    processed_events,
    processed_occurrences,
    event_embeddings,
    artifact_dir="artifacts"
):
    """Save validated recommendation system artifacts."""

    artifact_dir = Path(artifact_dir)

    # Validate dataset availability
    if processed_events.empty:
        raise ValueError("No parent events available.")

    if processed_occurrences.empty:
        raise ValueError("No occurrences available.")

    # Validate embedding dimensions
    expected_shape = (
        len(processed_events),
        EMBEDDING_DIMENSION
    )

    if event_embeddings.shape != expected_shape:
        raise ValueError("Event and embedding shape mismatch.")

    if event_embeddings.dtype != np.float32:
        raise ValueError("Unexpected embedding data type.")

    # Validate parent event identifiers
    if processed_events["id"].isna().any():
        raise ValueError("Missing parent event IDs.")

    if not processed_events["id"].is_unique:
        raise ValueError("Duplicate parent event IDs.")

    # Validate occurrence identifiers
    if processed_occurrences[
        ["instance_id", "event_id"]
    ].isna().any().any():
        raise ValueError("Missing occurrence identifiers.")

    if not processed_occurrences["instance_id"].is_unique:
        raise ValueError("Duplicate occurrence IDs.")

    # Validate referential integrity
    if not processed_occurrences["event_id"].isin(
        processed_events["id"]
    ).all():
        raise ValueError("Orphan occurrences detected.")

    # Validate scheduling information
    if processed_occurrences["start"].isna().any():
        raise ValueError("Missing occurrence start times.")

    # Validate embedding values
    if not np.isfinite(event_embeddings).all():
        raise ValueError("Invalid embedding values.")

    if not np.allclose(
        np.linalg.norm(event_embeddings, axis=1),
        1.0,
        atol=1e-6
    ):
        raise ValueError("Embeddings are not normalized.")

    # Create artifact directory
    artifact_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define file paths
    events_path = artifact_dir / "events.csv"
    occurrences_path = artifact_dir / "occurrences.csv"
    embeddings_path = artifact_dir / "embeddings.npy"
    metadata_path = artifact_dir / "metadata.json"

    # Save datasets
    processed_events.to_csv(
        events_path,
        index=False
    )

    processed_occurrences.to_csv(
        occurrences_path,
        index=False
    )

    np.save(
        embeddings_path,
        event_embeddings,
        allow_pickle=False
    )

    # Construct metadata
    metadata = {
        "artifact_schema_version": 2,
        "model_id": MODEL_ID,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "number_of_events": len(processed_events),
        "number_of_occurrences": len(processed_occurrences),
        "embedding_dimension": EMBEDDING_DIMENSION,
        "embedding_dtype": str(event_embeddings.dtype),
        "normalized_embeddings": True,
        "campus_timezone": "America/Chicago",
        "event_ids": processed_events["id"].astype(str).tolist(),
        "events_checksum": file_checksum(events_path),
        "occurrences_checksum": file_checksum(occurrences_path),
        "embeddings_checksum": file_checksum(embeddings_path)
    }

    with metadata_path.open("w") as file:
        json.dump(metadata, file, indent=4)

    return metadata


def load_artifacts(artifact_dir="artifacts"):
    """Load and validate occurrence-aware recommendation artifacts."""

    artifact_dir = Path(artifact_dir)

    # Define artifact paths
    events_path = artifact_dir / "events.csv"
    occurrences_path = artifact_dir / "occurrences.csv"
    embeddings_path = artifact_dir / "embeddings.npy"
    metadata_path = artifact_dir / "metadata.json"

    # Validate file availability
    for path in [
        events_path,
        occurrences_path,
        embeddings_path,
        metadata_path
    ]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing artifact: {path}"
            )

    # Load metadata
    with metadata_path.open("r") as file:
        metadata = json.load(file)

    # Validate schema and model compatibility
    if metadata.get("artifact_schema_version") != 2:
        raise ValueError("Incompatible artifact schema.")

    if metadata["model_id"] != MODEL_ID:
        raise ValueError("Embedding model mismatch.")

    if metadata["embedding_dimension"] != EMBEDDING_DIMENSION:
        raise ValueError("Embedding dimension mismatch.")

    if metadata["campus_timezone"] != "America/Chicago":
        raise ValueError("Campus timezone mismatch.")

    if metadata["normalized_embeddings"] is not True:
        raise ValueError("Expected normalized embeddings.")

    # Validate file checksums
    artifact_checksums = {
        events_path: metadata["events_checksum"],
        occurrences_path: metadata["occurrences_checksum"],
        embeddings_path: metadata["embeddings_checksum"]
    }

    for path, expected_checksum in artifact_checksums.items():

        if file_checksum(path) != expected_checksum:
            raise ValueError(
                f"Checksum mismatch: {path.name}"
            )

    # Load parent events
    events = pd.read_csv(
        events_path,
        dtype={"id": str},
        keep_default_na=False
    )

    # Load event occurrences
    occurrences = pd.read_csv(
        occurrences_path,
        dtype={
            "instance_id": str,
            "event_id": str,
            "all_day": str
        },
        keep_default_na=False
    )

    # Restore timestamp data types
    timestamp_columns = [
        "start",
        "end",
        "effective_end"
    ]

    for column in timestamp_columns:

        occurrences[column] = pd.to_datetime(
            occurrences[column].replace("", pd.NA),
            format="ISO8601",
            errors="raise",
            utc=True
        )

    # Restore Boolean data type
    occurrences["all_day"] = occurrences["all_day"].map({
        "True": True,
        "False": False
    })

    if occurrences["all_day"].isna().any():
        raise ValueError("Invalid all-day indicators.")

    occurrences["all_day"] = (
        occurrences["all_day"].astype(bool)
    )

    # Load semantic embeddings
    embeddings = np.load(
        embeddings_path,
        allow_pickle=False
    )

    # Validate dataset counts
    if len(events) != metadata["number_of_events"]:
        raise ValueError("Parent event count mismatch.")

    if len(occurrences) != metadata["number_of_occurrences"]:
        raise ValueError("Occurrence count mismatch.")

    # Validate identifiers
    if events["id"].str.strip().eq("").any():
        raise ValueError("Missing parent event IDs.")

    if not events["id"].is_unique:
        raise ValueError("Duplicate parent event IDs.")

    if occurrences[
        ["instance_id", "event_id"]
    ].apply(lambda column: column.str.strip().eq("")).any().any():
        raise ValueError("Missing occurrence identifiers.")

    if not occurrences["instance_id"].is_unique:
        raise ValueError("Duplicate occurrence IDs.")

    # Validate referential integrity
    if not occurrences["event_id"].isin(events["id"]).all():
        raise ValueError("Orphan occurrences detected.")

    # Validate scheduling information
    if occurrences["start"].isna().any():
        raise ValueError("Missing occurrence start times.")

    if (
        occurrences["effective_end"]
        < occurrences["start"]
    ).any():
        raise ValueError("Invalid effective end times.")

    if occurrences.loc[
        occurrences["all_day"],
        "effective_end"
    ].isna().any():
        raise ValueError("Missing all-day effective end times.")

    # Validate event-to-embedding alignment
    if events["id"].tolist() != metadata["event_ids"]:
        raise ValueError("Event ID alignment mismatch.")

    expected_shape = (
        len(events),
        EMBEDDING_DIMENSION
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Embedding shape mismatch.")

    if embeddings.dtype != np.float32:
        raise ValueError("Unexpected embedding data type.")

    if str(embeddings.dtype) != metadata["embedding_dtype"]:
        raise ValueError("Embedding metadata mismatch.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values.")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-6
    ):
        raise ValueError("Embeddings are not normalized.")

    return events, occurrences, embeddings, metadata


import os
import shutil
from uuid import uuid4


def publish_artifacts(
    processed_events,
    processed_occurrences,
    event_embeddings,
    artifact_dir="artifacts"
):
    """Validate and publish a new artifact snapshot."""

    artifact_dir = Path(artifact_dir)

    snapshots_dir = artifact_dir / "snapshots"

    snapshots_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot_id = (
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
        + "_"
        + uuid4().hex[:8]
    )

    snapshot_dir = snapshots_dir / snapshot_id

    pointer_path = artifact_dir / "current.json"

    temporary_pointer = (
        artifact_dir / f".current_{snapshot_id}.tmp"
    )

    try:

        # Save the new snapshot
        metadata = save_artifacts(
            processed_events,
            processed_occurrences,
            event_embeddings,
            artifact_dir=snapshot_dir
        )

        # Validate the saved snapshot
        load_artifacts(
            artifact_dir=snapshot_dir
        )

        # Prepare the new active snapshot pointer
        pointer = {
            "snapshot_id": snapshot_id,
            "generated_at_utc": metadata[
                "generated_at_utc"
            ]
        }

        with temporary_pointer.open("w") as file:
            json.dump(pointer, file, indent=4)

        # Atomically activate the validated snapshot
        os.replace(
            temporary_pointer,
            pointer_path
        )

    except Exception:

        # Remove incomplete refresh files
        shutil.rmtree(
            snapshot_dir,
            ignore_errors=True
        )

        temporary_pointer.unlink(
            missing_ok=True
        )

        raise

    return pointer


def load_current_artifacts(
    artifact_dir="artifacts"
):
    """Load the currently active artifact snapshot."""

    artifact_dir = Path(artifact_dir)

    pointer_path = artifact_dir / "current.json"

    if not pointer_path.is_file():
        raise FileNotFoundError(
            "No active artifact snapshot found."
        )

    with pointer_path.open("r") as file:
        pointer = json.load(file)

    snapshot_id = pointer["snapshot_id"]

    snapshot_dir = (
        artifact_dir
        / "snapshots"
        / snapshot_id
    )

    return load_artifacts(
        artifact_dir=snapshot_dir
    )
