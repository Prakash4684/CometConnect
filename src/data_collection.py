
import time
import requests
import pandas as pd


API_URL = "https://calendar.utdallas.edu/api/2/events"


EVENT_COLUMNS = [
    "id",
    "title",
    "description_text",
    "first_date",
    "last_date",
    "location_name",
    "tags",
    "localist_url"
]


ADDITIONAL_EVENT_COLUMNS = [
    "status",
    "private",
    "recurring",
    "experience",
    "free",
    "ticket_cost",
    "ticket_url",
    "has_register",
    "photo_url",
    "room_number",
    "updated_at",
    "filters"
]


OCCURRENCE_COLUMNS = [
    "instance_id",
    "event_id",
    "start",
    "end",
    "all_day"
]


def collect_events(days=30, page_size=100, max_pages=100):
    """Collect parent events and individual event occurrences."""

    if min(days, page_size, max_pages) < 1:
        raise ValueError("Collection parameters must be positive.")

    event_records = []
    occurrence_records = []

    for page in range(1, max_pages + 1):

        params = {
            "days": days,
            "pp": page_size,
            "page": page
        }

        response = requests.get(
            API_URL,
            params=params,
            timeout=20
        )

        response.raise_for_status()

        data = response.json()

        events = data["events"]

        if not events:
            break

        for item in events:

            event = item["event"]

            if event.get("id") is None:
                continue

            event_id = str(event["id"])

            # Extract parent event information
            event_record = {
                column: event.get(column)
                for column in (
                    EVENT_COLUMNS + ADDITIONAL_EVENT_COLUMNS
                )
            }

            event_record["id"] = event_id

            event_records.append(event_record)

            # Extract individual occurrences
            for instance_item in event.get("event_instances") or []:

                instance = instance_item["event_instance"]

                if instance.get("id") is None:
                    continue

                if str(instance.get("event_id")) != event_id:
                    raise ValueError("Occurrence parent ID mismatch.")

                occurrence_records.append({
                    "instance_id": str(instance["id"]),
                    "event_id": event_id,
                    "start": instance.get("start"),
                    "end": instance.get("end"),
                    "all_day": instance.get("all_day")
                })

        pagination = data.get("page", {})
        total_pages = pagination.get("total")

        if total_pages is not None and page >= int(total_pages):
            break

        time.sleep(1)

    else:
        raise RuntimeError("Pagination safety limit reached.")

    # Construct parent event dataset
    events_df = pd.DataFrame(
        event_records,
        columns=EVENT_COLUMNS + ADDITIONAL_EVENT_COLUMNS
    )

    events_df = events_df.drop_duplicates(
        subset=["id"]
    ).reset_index(drop=True)

    # Construct occurrence dataset
    occurrences_df = pd.DataFrame(
        occurrence_records,
        columns=OCCURRENCE_COLUMNS
    )

    occurrences_df = occurrences_df.drop_duplicates(
        subset=["instance_id"]
    ).reset_index(drop=True)

    return events_df, occurrences_df
