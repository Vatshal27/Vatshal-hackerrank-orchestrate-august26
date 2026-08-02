from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import pandas as pd

from config import (
    DATASET_DIR,
    DATASET_FILES,
    MEDIA_DIR,
    create_project_directories,
)


@dataclass
class Dataset:
    messages: pd.DataFrame
    sample_messages: pd.DataFrame
    users: pd.DataFrame
    groups: pd.DataFrame
    group_members: pd.DataFrame
    business_accounts: pd.DataFrame
    user_business_history: pd.DataFrame
    message_history: pd.DataFrame
    message_events: pd.DataFrame
    images: pd.DataFrame
    voice_notes: pd.DataFrame
    daily_notification_summary: pd.DataFrame


REQUIRED_COLUMNS: dict[str, set[str]] = {
    "messages": {
        "message_id",
        "user_id",
        "conversation_type",
        "group_id",
        "business_id",
        "sender_user_id",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
        "forwarded_count",
    },
    "message_history": {
        "message_id",
        "user_id",
        "conversation_type",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
    },
    "message_events": {
        "message_id",
    },
    "users": {
        "user_id",
    },
    "groups": {
        "group_id",
    },
    "group_members": {
        "user_id",
        "group_id",
    },
    "business_accounts": {
        "business_id",
    },
    "user_business_history": {
        "user_id",
        "business_id",
    },
    "images": {
        "image_id",
        "file_path",
    },
    "voice_notes": {
        "voice_note_id",
        "file_path",
    },
    "daily_notification_summary": {
        "user_id",
    },
}


def read_csv(filename: str) -> pd.DataFrame:
    """Read one required CSV file from the dataset directory."""
    path = DATASET_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required dataset file was not found: {path}"
        )

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Dataset file is empty: {path}") from error
    except pd.errors.ParserError as error:
        raise ValueError(
            f"Could not parse dataset file: {path}"
        ) from error


def load_dataset() -> Dataset:
    """Load all challenge data into a structured Dataset object."""
    create_project_directories()

    loaded_tables = {
        table_name: read_csv(filename)
        for table_name, filename in DATASET_FILES.items()
    }

    return Dataset(**loaded_tables)


def validate_required_columns(dataset: Dataset) -> None:
    """Check that the columns required by the pipeline exist."""
    errors: list[str] = []

    for table_name, required_columns in REQUIRED_COLUMNS.items():
        dataframe = getattr(dataset, table_name)
        missing_columns = required_columns - set(dataframe.columns)

        if missing_columns:
            errors.append(
                f"{table_name}: missing {sorted(missing_columns)}"
            )

    if errors:
        formatted_errors = "\n".join(
            f"- {error}" for error in errors
        )

        raise ValueError(
            "Dataset column validation failed:\n"
            f"{formatted_errors}"
        )


def validate_unique_ids(dataset: Dataset) -> None:
    """Check uniqueness of primary message identifiers."""
    tables_to_check = {
        "messages": dataset.messages,
        "message_history": dataset.message_history,
    }

    for table_name, dataframe in tables_to_check.items():
        duplicate_mask = dataframe["message_id"].duplicated(
            keep=False
        )

        if duplicate_mask.any():
            duplicate_ids = (
                dataframe.loc[duplicate_mask, "message_id"]
                .astype(str)
                .unique()
                .tolist()
            )

            raise ValueError(
                f"{table_name} contains duplicate message IDs: "
                f"{duplicate_ids[:10]}"
            )


def validate_message_events(dataset: Dataset) -> None:
    """Check that historical events reference historical messages."""
    history_ids = set(
        dataset.message_history["message_id"]
        .dropna()
        .astype(str)
    )

    event_ids = set(
        dataset.message_events["message_id"]
        .dropna()
        .astype(str)
    )

    unknown_event_ids = event_ids - history_ids

    if unknown_event_ids:
        raise ValueError(
            "message_events.csv contains message IDs that are not "
            "present in message_history.csv: "
            f"{sorted(unknown_event_ids)[:10]}"
        )


def validate_media_references(dataset: Dataset) -> None:
    """Check whether media metadata points to existing files."""
    missing_files: list[str] = []

    media_tables = [
        (dataset.images, "image_id"),
        (dataset.voice_notes, "voice_note_id"),
    ]

    for dataframe, id_column in media_tables:
        for _, row in dataframe.iterrows():
            raw_path = row.get("file_path")

            if pd.isna(raw_path):
                missing_files.append(
                    f"{row.get(id_column)}: empty file path"
                )
                continue

            media_path = DATASET_DIR / str(raw_path)

            if not media_path.exists():
                alternative_path = MEDIA_DIR / str(raw_path)

                if not alternative_path.exists():
                    missing_files.append(
                        f"{row.get(id_column)}: {raw_path}"
                    )

    if missing_files:
        preview = "\n".join(
            f"- {item}" for item in missing_files[:20]
        )

        raise FileNotFoundError(
            "Some referenced media files were not found:\n"
            f"{preview}"
        )


def convert_datetime_columns(dataset: Dataset) -> None:
    """Convert timestamp-like columns when they are present."""
    timestamp_candidates = {
        "created_at",
        "updated_at",
        "last_active_at",
        "last_interaction_at",
        "promotions_opted_out_at",
        "relationship_started_at",
        "summary_date",
    }

    for dataset_field in fields(dataset):
        dataframe = getattr(dataset, dataset_field.name)

        for column in timestamp_candidates:
            if column not in dataframe.columns:
                continue

            dataframe[column] = pd.to_datetime(
                dataframe[column],
                errors="coerce",
                utc=True,
            )


def fill_common_missing_values(dataset: Dataset) -> None:
    """Normalize common nullable message fields."""
    message_tables = [
        dataset.messages,
        dataset.message_history,
    ]

    text_columns = [
        "message_text",
        "conversation_type",
        "media_type",
        "media_id",
        "group_id",
        "business_id",
        "sender_user_id",
    ]

    for dataframe in message_tables:
        for column in text_columns:
            if column in dataframe.columns:
                dataframe[column] = (
                    dataframe[column]
                    .fillna("")
                    .astype(str)
                    .replace("nan", "")
                )

        if "forwarded_count" in dataframe.columns:
            dataframe["forwarded_count"] = (
                pd.to_numeric(
                    dataframe["forwarded_count"],
                    errors="coerce",
                )
                .fillna(0)
                .clip(lower=0)
                .astype(int)
            )


def validate_dataset(
    dataset: Dataset,
    check_media_files: bool = True,
) -> None:
    """Run all dataset integrity checks."""
    validate_required_columns(dataset)
    validate_unique_ids(dataset)
    validate_message_events(dataset)

    if check_media_files:
        validate_media_references(dataset)


def prepare_dataset(
    check_media_files: bool = True,
) -> Dataset:
    """Load, normalize and validate the complete dataset."""
    dataset = load_dataset()

    fill_common_missing_values(dataset)
    convert_datetime_columns(dataset)
    validate_dataset(
        dataset,
        check_media_files=check_media_files,
    )

    return dataset


def build_lookup(
    dataframe: pd.DataFrame,
    key_column: str,
) -> dict[str, dict[str, Any]]:
    """Convert a table into a dictionary indexed by one column."""
    if key_column not in dataframe.columns:
        raise KeyError(
            f"Column '{key_column}' does not exist in the table."
        )

    lookup: dict[str, dict[str, Any]] = {}

    for row in dataframe.to_dict(orient="records"):
        key = row.get(key_column)

        if pd.isna(key):
            continue

        lookup[str(key)] = row

    return lookup


def build_dataset_lookups(
    dataset: Dataset,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Create frequently used lookup dictionaries."""
    return {
        "users": build_lookup(dataset.users, "user_id"),
        "groups": build_lookup(dataset.groups, "group_id"),
        "businesses": build_lookup(
            dataset.business_accounts,
            "business_id",
        ),
        "images": build_lookup(dataset.images, "image_id"),
        "voice_notes": build_lookup(
            dataset.voice_notes,
            "voice_note_id",
        ),
    }


def print_dataset_summary(dataset: Dataset) -> None:
    """Print dimensions and selected dataset diagnostics."""
    print("\nDataset summary")
    print("=" * 64)

    for dataset_field in fields(dataset):
        dataframe = getattr(dataset, dataset_field.name)

        print(
            f"{dataset_field.name:<30}"
            f"{len(dataframe):>6} rows   "
            f"{len(dataframe.columns):>3} columns"
        )

    incoming_media_counts = (
        dataset.messages["media_type"]
        .replace("", "text")
        .value_counts(dropna=False)
        .to_dict()
    )

    conversation_counts = (
        dataset.messages["conversation_type"]
        .value_counts(dropna=False)
        .to_dict()
    )

    print("\nIncoming conversation types:")
    for conversation_type, count in conversation_counts.items():
        print(f"  {conversation_type or 'unknown'}: {count}")

    print("\nIncoming media types:")
    for media_type, count in incoming_media_counts.items():
        print(f"  {media_type or 'text'}: {count}")


if __name__ == "__main__":
    prepared_dataset = prepare_dataset(
        check_media_files=True
    )

    print_dataset_summary(prepared_dataset)
    build_dataset_lookups(prepared_dataset)

    print("\nDataset loaded and validated successfully.")