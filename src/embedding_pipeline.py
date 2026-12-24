
import numpy as np
import torch

from sentence_transformers import SentenceTransformer


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
BATCH_SIZE = 32


def load_embedding_model(device="cpu", cpu_threads=2):
    """Load the selected semantic embedding model."""

    if cpu_threads < 1:
        raise ValueError("CPU threads must be positive.")

    if device == "cpu":
        torch.set_num_threads(cpu_threads)

    model = SentenceTransformer(
        MODEL_ID,
        device=device
    )

    return model


def generate_event_embeddings(processed_events, model):
    """Generate normalized semantic embeddings for events."""

    if processed_events.empty:
        raise ValueError("No events available for embedding.")

    if "combined_feature" not in processed_events.columns:
        raise ValueError("Missing combined_feature column.")

    event_texts = (
        processed_events["combined_feature"]
        .fillna("")
        .tolist()
    )

    embeddings = model.encode(
        event_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = embeddings.astype(np.float32)

    expected_shape = (
        len(processed_events),
        EMBEDDING_DIMENSION
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Unexpected embedding dimensions.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values detected.")

    return embeddings
