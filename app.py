
import json
import streamlit as st
import pandas as pd
import logging

from pathlib import Path

from src.embedding_pipeline import load_embedding_model
from src.artifact_store import load_artifacts
from src.recommender import recommend_eligible_events


# Application configuration

PROJECT_ROOT = Path(__file__).resolve().parent

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

ONLINE_CPU_THREADS = 2

CAMPUS_TIMEZONE = "America/Chicago"

logger = logging.getLogger(__name__)

# Page configuration

st.set_page_config(
    page_title="CometConnect",
    page_icon="☄️",
    layout="wide"
)


# Model caching

@st.cache_resource
def get_embedding_model():

    return load_embedding_model(
        device="cpu",
        cpu_threads=ONLINE_CPU_THREADS
    )


# Artifact caching

@st.cache_data
def get_production_artifacts(snapshot_id):

    snapshot_dir = (
        ARTIFACT_DIR
        / "snapshots"
        / snapshot_id
    )

    return load_artifacts(
        artifact_dir=snapshot_dir
    )


# Identify the active production snapshot

def get_active_snapshot_id():

    pointer_path = ARTIFACT_DIR / "current.json"

    with pointer_path.open("r") as file:

        pointer = json.load(file)

    return pointer["snapshot_id"]

# Event recommendation display

def render_event_card(event):

    start = pd.Timestamp(
        event["start"]
    ).tz_convert(CAMPUS_TIMEZONE)

    event_date = start.strftime(
        "%A, %B %d, %Y"
    )

    if event["all_day"]:

        event_time = "All-day event"

    else:

        event_time = start.strftime(
            "%I:%M %p %Z"
        )

        if pd.notna(event["end"]):

            end = pd.Timestamp(
                event["end"]
            ).tz_convert(CAMPUS_TIMEZONE)

            if end.date() == start.date():

                event_time += (
                    f" – {end.strftime('%I:%M %p %Z')}"
                )

            else:

                event_time += (
                    f" – {end.strftime('%b %d, %I:%M %p %Z')}"
                )

    location = str(
        event.get("location_name", "")
    ).strip()

    experience = str(
        event.get("experience", "")
    ).strip().lower()

    if experience == "virtual":

        location = "Virtual event"

    elif not location or location == "Not specified":

        location = "Location not specified"

    description = str(
        event.get("description_text", "")
    ).strip()

    event_url = str(
        event.get("localist_url", "")
    ).strip()

    photo_url = str(
        event.get("photo_url", "")
    ).strip()

    with st.container(border=True):

        st.caption(
            f"Recommendation #{int(event['rank'])}"
        )

        if photo_url.startswith("https://"):

            image_col, details_col = st.columns([1, 2])

            with image_col:

                st.image(
                    photo_url,
                    width="stretch"
                )

        else:

            details_col = st.container()

        with details_col:

            st.subheader(event["title"])

            st.write(f"📅 {event_date}")

            st.write(f"🕒 {event_time}")

            st.write(f"📍 {location}")

        if description:

            with st.expander("Event description"):

                st.text(description)

        st.caption(
            f"Semantic similarity: "
            f"{event['similarity_score']:.3f}",
            help=(
            "Measures how closely the event content "
            "matches your interests. Higher scores "
            "indicate stronger semantic similarity. "
            "This is not a probability or percentage."
            )
        )

        if event_url.startswith("https://"):

            st.link_button(
                "View official event",
                event_url,
                type="primary"
            )
# Application header

st.html(
    """
    <div style="
        background-color: #154734;
        padding: 32px;
        border-radius: 16px;
        border-bottom: 5px solid #E87500;
        margin-bottom: 24px;
    ">
        <h1 style="
            color: white;
            margin: 0;
            padding: 0;
            font-size: 42px;
        ">
            ☄️ CometConnect
        </h1>

        <h3 style="
            color: white;
            margin-top: 12px;
        ">
            Your campus. Your interests.
        </h3>

        <p style="
            color: #D8E9E0;
            font-size: 17px;
            margin-bottom: 0;
        ">
            Discover meaningful campus experiences
            through personalized event recommendations.
        </p>
    </div>
    """
)
# Load production resources

try:

    with st.spinner("Loading recommendation system..."):

        snapshot_id = get_active_snapshot_id()

        (
            events,
            occurrences,
            event_embeddings,
            metadata
        ) = get_production_artifacts(snapshot_id)

        embedding_model = get_embedding_model()

except Exception:
    logger.exception(
        "Failed to load production recommendation resources."
    )

    st.error(
        "The recommendation system is temporarily unavailable. "
        "Please try again later."
    )

    st.stop()

# Dataset overview

col1, col2 = st.columns(2)

col1.metric(
    "Campus events",
    len(events),
    border=True
)

col2.metric(
    "Event occurrences",
    len(occurrences),
    border=True
)
# Dataset freshness

last_updated = pd.Timestamp(
    metadata["generated_at_utc"]
).tz_convert(CAMPUS_TIMEZONE)

st.caption(
    f"Dataset last updated: "
    f"{last_updated.strftime('%B %d, %Y at %I:%M %p %Z')}"
)

# Dataset freshness monitoring

dataset_age = (
    pd.Timestamp.now(tz="UTC") - last_updated
)

if dataset_age > pd.Timedelta(hours=48):

    st.warning(
        "Campus event data has not been refreshed "
        "in over 48 hours. Please check official "
        "event listings for the latest information."
    )

st.divider()

# Student recommendation form

st.header("Find your next campus event")

with st.form("recommendation_form"):

    interest_input = st.text_area(
        "What are you interested in?",
        placeholder=(
            "e.g. Data science, machine learning, "
            "networking"
        ),
        max_chars=500,
        help="Separate your interests with commas."
    )

    days = st.radio(
        "Event time window",
        options=[7, 14, 30],
        index=2,
        horizontal=True,
        format_func=lambda value: f"Next {value} days"
    )

    top_k = st.slider(
        "Maximum recommendations",
        min_value=1,
        max_value=10,
        value=5
    )

    submitted = st.form_submit_button(
        "Find my events",
        type="primary"
    )


# Recommendation generation

if not submitted:

    st.info(
        "Enter your interests above to discover "
        "personalized campus events. Try interests "
        "such as technology, career development, "
        "sports, volunteering, or arts and culture."
    )

if submitted:

    interests = [
        interest.strip()
        for interest in interest_input.split(",")
        if interest.strip()
    ]

    if not interests:

        st.warning(
            "Please enter at least one interest."
        )

    else:

        with st.spinner(
            "Finding relevant campus events..."
        ):

            recommendations = recommend_eligible_events(
                interests=interests,
                events=events,
                occurrences=occurrences,
                event_embeddings=event_embeddings,
                model=embedding_model,
                top_k=top_k,
                days=days
            )

        if recommendations.empty:

            st.info(
                "No sufficiently relevant events were found. "
                "Try different interests or a longer time window."
            )

        else:

            st.subheader("Your recommended events")

            st.write(
                f"Found {len(recommendations)} "
                "matching events."
            )

            for _, event in recommendations.iterrows():

                render_event_card(event)


# Application footer

st.divider()

st.caption(
    "Independent student project. "
    "Not an official UT Dallas application."
)