from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import (
    CACHE_DIR,
    EMBEDDING_BATCH_SIZE,
    MAX_EVIDENCE_MESSAGES,
    SIMILARITY_EVIDENCE_THRESHOLD,
    TEXT_EMBEDDING_MODEL,
)
from data import Dataset


INCOMING_EMBEDDINGS_PATH = (
    CACHE_DIR / "incoming_embeddings.npy"
)

HISTORY_EMBEDDINGS_PATH = (
    CACHE_DIR / "history_embeddings.npy"
)

USER_EMBEDDINGS_PATH = (
    CACHE_DIR / "user_preference_embeddings.npz"
)

SIMILAR_HISTORY_PATH = (
    CACHE_DIR / "similar_history.csv"
)

def safe_numeric(
    value: Any,
    default: float = 0.0,
) -> float:
    """Convert a nullable value into a finite float."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default

    if not np.isfinite(number):
        return default

    return number


def safe_rate(
    numerator: float,
    denominator: float,
) -> float:
    """Return a bounded ratio."""
    if denominator <= 0:
        return 0.0

    return max(
        0.0,
        min(1.0, numerator / denominator),
    )


def clamp_score(value: float) -> float:
    """Clamp a value to the range 0–1."""
    return max(
        0.0,
        min(1.0, float(value)),
    )


def get_event_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    """Find the first event column present in a dataframe."""
    for column in candidates:
        if column in dataframe.columns:
            return column

    return None


def build_history_with_events(
    dataset: Dataset,
) -> pd.DataFrame:
    """Join historical messages with user interaction events."""
    events = dataset.message_events.copy()

    overlapping_columns = [
        column
        for column in events.columns
        if column != "message_id"
        and column in dataset.message_history.columns
    ]

    if overlapping_columns:
        events = events.drop(
            columns=overlapping_columns,
            errors="ignore",
        )

    return dataset.message_history.merge(
        events,
        on="message_id",
        how="left",
        validate="one_to_one",
    )


def calculate_reply_speed_score(
    reaction_times: pd.Series,
) -> float:
    """Convert median reply time into a relationship signal."""
    values = pd.to_numeric(
        reaction_times,
        errors="coerce",
    ).dropna()

    if values.empty:
        return 0.0

    median_minutes = float(values.median())

    return clamp_score(
        1.0 - median_minutes / 120.0
    )


def calculate_personal_relationships(
    dataset: Dataset,
) -> pd.DataFrame:
    """Calculate user-to-personal-sender relationship strength."""
    history = build_history_with_events(dataset)

    personal_history = history.loc[
        history["conversation_type"].eq("personal")
        & history["sender_user_id"]
        .fillna("")
        .astype(str)
        .ne("")
    ].copy()

    columns = [
        "user_id",
        "sender_user_id",
        "relationship_score",
        "open_rate",
        "reply_rate",
        "dismissal_rate",
        "report_rate",
        "interaction_count",
    ]

    if personal_history.empty:
        return pd.DataFrame(columns=columns)

    opened_column = get_event_column(
        personal_history,
        ["message_opened", "opened"],
    )

    replied_column = get_event_column(
        personal_history,
        ["message_replied", "replied"],
    )

    dismissed_column = get_event_column(
        personal_history,
        [
            "notification_dismissed",
            "dismissed",
        ],
    )

    reported_column = get_event_column(
        personal_history,
        ["message_reported", "reported"],
    )

    reaction_column = get_event_column(
        personal_history,
        [
            "reaction_time_minutes",
            "response_time_minutes",
        ],
    )

    rows: list[dict[str, Any]] = []

    grouped = personal_history.groupby(
        ["user_id", "sender_user_id"],
        dropna=False,
    )

    for (user_id, sender_id), group in grouped:
        interaction_count = len(group)

        open_rate = (
            pd.to_numeric(
                group[opened_column],
                errors="coerce",
            )
            .fillna(0)
            .mean()
            if opened_column
            else 0.0
        )

        reply_rate = (
            pd.to_numeric(
                group[replied_column],
                errors="coerce",
            )
            .fillna(0)
            .mean()
            if replied_column
            else 0.0
        )

        dismissal_rate = (
            pd.to_numeric(
                group[dismissed_column],
                errors="coerce",
            )
            .fillna(0)
            .mean()
            if dismissed_column
            else 0.0
        )

        report_rate = (
            pd.to_numeric(
                group[reported_column],
                errors="coerce",
            )
            .fillna(0)
            .mean()
            if reported_column
            else 0.0
        )

        reply_speed_score = 0.0

        if replied_column and reaction_column:
            replied_mask = (
                pd.to_numeric(
                    group[replied_column],
                    errors="coerce",
                )
                .fillna(0)
                .eq(1)
            )

            reply_speed_score = (
                calculate_reply_speed_score(
                    group.loc[
                        replied_mask,
                        reaction_column,
                    ]
                )
            )

        evidence_strength = (
            interaction_count
            / (interaction_count + 4.0)
        )

        observed_score = (
            0.42 * float(reply_rate)
            + 0.28 * float(open_rate)
            + 0.20 * reply_speed_score
            - 0.06 * float(dismissal_rate)
            - 0.04 * float(report_rate)
        )

        relationship_score = (
            evidence_strength * observed_score
            + (1.0 - evidence_strength) * 0.25
        )

        rows.append(
            {
                "user_id": str(user_id),
                "sender_user_id": str(sender_id),
                "relationship_score": clamp_score(
                    relationship_score
                ),
                "open_rate": clamp_score(open_rate),
                "reply_rate": clamp_score(reply_rate),
                "dismissal_rate": clamp_score(
                    dismissal_rate
                ),
                "report_rate": clamp_score(
                    report_rate
                ),
                "interaction_count": interaction_count,
            }
        )

    return pd.DataFrame(rows, columns=columns)


def calculate_group_relationships(
    dataset: Dataset,
) -> pd.DataFrame:
    """Calculate each user's relationship with each group."""
    group_members = dataset.group_members.copy()

    columns = [
        "user_id",
        "group_id",
        "relationship_score",
        "read_rate",
        "reply_strength",
        "participation_strength",
        "dismissal_rate",
        "group_muted",
        "user_is_admin",
    ]

    if group_members.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []

    for row in group_members.to_dict(
        orient="records"
    ):
        reads = safe_numeric(
            row.get("messages_read_30d")
        )

        replies = safe_numeric(
            row.get("replies_sent_30d")
        )

        sent = safe_numeric(
            row.get("messages_sent_30d")
        )

        dismissed = safe_numeric(
            row.get(
                "notifications_dismissed_30d"
            )
        )

        muted = safe_numeric(
            row.get("group_muted_by_user")
        )

        activity_total = max(
            reads + dismissed,
            1.0,
        )

        read_rate = safe_rate(
            reads,
            activity_total,
        )

        dismissal_rate = safe_rate(
            dismissed,
            activity_total,
        )

        reply_strength = clamp_score(
            replies / 10.0
        )

        participation_strength = clamp_score(
            sent / 10.0
        )

        role = str(
            row.get("role", "")
        ).strip().lower()

        admin_bonus = (
            0.10 if role == "admin" else 0.0
        )

        relationship_score = (
            0.40 * read_rate
            + 0.25 * reply_strength
            + 0.18 * participation_strength
            + admin_bonus
            - 0.08 * dismissal_rate
            - 0.05 * int(muted > 0)
        )

        rows.append(
            {
                "user_id": str(
                    row.get("user_id", "")
                ),
                "group_id": str(
                    row.get("group_id", "")
                ),
                "relationship_score": clamp_score(
                    relationship_score
                ),
                "read_rate": read_rate,
                "reply_strength": reply_strength,
                "participation_strength": (
                    participation_strength
                ),
                "dismissal_rate": dismissal_rate,
                "group_muted": int(muted > 0),
                "user_is_admin": int(
                    role == "admin"
                ),
            }
        )

    return pd.DataFrame(rows, columns=columns)


def build_relationship_features(
    dataset: Dataset,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build personal and group relationship tables."""
    personal_relationships = (
        calculate_personal_relationships(dataset)
    )

    group_relationships = (
        calculate_group_relationships(dataset)
    )

    return (
        personal_relationships,
        group_relationships,
    )


def normalize_embedding_text(value: Any) -> str:
    """Return safe text for semantic encoding."""
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return "[EMPTY MESSAGE]"

    return text


def encode_texts(
    texts: list[str],
    model_name: str = TEXT_EMBEDDING_MODEL,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """
    Encode text using a multilingual Sentence Transformer.

    The model is loaded only inside this function, then released.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: "
            "pip install sentence-transformers"
        ) from error

    import gc

    print(f"Loading embedding model: {model_name}")

    model = SentenceTransformer(
        model_name,
        device="cpu",
    )

    normalized_texts = [
        normalize_embedding_text(text)
        for text in texts
    ]

    embeddings = model.encode(
        normalized_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    del model
    gc.collect()

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return embeddings.astype(np.float32)


def build_or_load_message_embeddings(
    incoming_content: pd.DataFrame,
    historical_content: pd.DataFrame,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create or reuse cached semantic embeddings.

    OCR and Whisper models are not loaded here.
    """
    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    incoming_cache_valid = (
        INCOMING_EMBEDDINGS_PATH.exists()
        and not force
    )

    history_cache_valid = (
        HISTORY_EMBEDDINGS_PATH.exists()
        and not force
    )

    if incoming_cache_valid:
        incoming_embeddings = np.load(
            INCOMING_EMBEDDINGS_PATH
        )
    else:
        print("Encoding incoming messages...")

        incoming_embeddings = encode_texts(
            incoming_content["combined_text"]
            .fillna("")
            .tolist()
        )

        np.save(
            INCOMING_EMBEDDINGS_PATH,
            incoming_embeddings,
        )

    if history_cache_valid:
        history_embeddings = np.load(
            HISTORY_EMBEDDINGS_PATH
        )
    else:
        print("Encoding historical messages...")

        history_embeddings = encode_texts(
            historical_content["combined_text"]
            .fillna("")
            .tolist()
        )

        np.save(
            HISTORY_EMBEDDINGS_PATH,
            history_embeddings,
        )

    if len(incoming_embeddings) != len(incoming_content):
        raise ValueError(
            "Incoming embedding count does not match "
            "incoming content rows."
        )

    if len(history_embeddings) != len(historical_content):
        raise ValueError(
            "Historical embedding count does not match "
            "historical content rows."
        )

    return incoming_embeddings, history_embeddings


def find_event_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate

    return None


def calculate_interaction_weight(
    row: pd.Series,
) -> float:
    """
    Convert a historical user reaction into a preference weight.

    Positive interactions pull the user profile toward similar
    messages. Negative interactions push against them.
    """
    opened_column = find_event_column(
        row.to_frame().T,
        ["message_opened", "opened"],
    )

    replied_column = find_event_column(
        row.to_frame().T,
        ["message_replied", "replied"],
    )

    dismissed_column = find_event_column(
        row.to_frame().T,
        [
            "notification_dismissed",
            "dismissed",
        ],
    )

    muted_column = find_event_column(
        row.to_frame().T,
        [
            "muted_after_message",
            "message_muted",
        ],
    )

    reported_column = find_event_column(
        row.to_frame().T,
        [
            "message_reported",
            "reported",
        ],
    )

    reaction_column = find_event_column(
        row.to_frame().T,
        [
            "reaction_time_minutes",
            "response_time_minutes",
        ],
    )

    opened = safe_numeric(
        row.get(opened_column),
    ) if opened_column else 0.0

    replied = safe_numeric(
        row.get(replied_column),
    ) if replied_column else 0.0

    dismissed = safe_numeric(
        row.get(dismissed_column),
    ) if dismissed_column else 0.0

    muted = safe_numeric(
        row.get(muted_column),
    ) if muted_column else 0.0

    reported = safe_numeric(
        row.get(reported_column),
    ) if reported_column else 0.0

    reaction_time = safe_numeric(
        row.get(reaction_column),
        default=9999.0,
    ) if reaction_column else 9999.0

    if reported >= 1:
        return -1.20

    if muted >= 1:
        return -1.00

    if replied >= 1:
        if reaction_time <= 10:
            return 1.00

        if reaction_time <= 60:
            return 0.85

        return 0.70

    if dismissed >= 1:
        return -0.55

    if opened >= 1:
        if reaction_time <= 10:
            return 0.50

        return 0.25

    return -0.05


def build_user_preference_embeddings(
    dataset: Dataset,
    history_embeddings: np.ndarray,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """
    Build one semantic preference embedding per user.

    The representation is a weighted combination of historical
    messages based on opens, replies, dismissals, mutes and reports.
    """
    if USER_EMBEDDINGS_PATH.exists() and not force:
        loaded = np.load(
            USER_EMBEDDINGS_PATH,
            allow_pickle=False,
        )

        return {
            user_id: loaded[user_id]
            for user_id in loaded.files
        }

    history_with_events = build_history_with_events(
        dataset
    ).reset_index(drop=True)

    if len(history_with_events) != len(history_embeddings):
        raise ValueError(
            "History rows and history embeddings are misaligned."
        )

    user_embeddings: dict[str, np.ndarray] = {}

    for user_id, group in history_with_events.groupby(
        "user_id",
        sort=False,
    ):
        row_indices = group.index.to_numpy()

        user_message_embeddings = (
            history_embeddings[row_indices]
        )

        weights = np.array(
            [
                calculate_interaction_weight(row)
                for _, row in group.iterrows()
            ],
            dtype=np.float32,
        )

        denominator = np.abs(weights).sum()

        if denominator <= 0:
            preference_embedding = np.zeros(
                history_embeddings.shape[1],
                dtype=np.float32,
            )
        else:
            preference_embedding = (
                user_message_embeddings
                * weights[:, None]
            ).sum(axis=0) / denominator

            norm = np.linalg.norm(
                preference_embedding
            )

            if norm > 0:
                preference_embedding = (
                    preference_embedding / norm
                )

        user_embeddings[str(user_id)] = (
            preference_embedding.astype(np.float32)
        )

    np.savez_compressed(
        USER_EMBEDDINGS_PATH,
        **user_embeddings,
    )

    return user_embeddings


def calculate_user_message_affinity(
    messages: pd.DataFrame,
    message_embeddings: np.ndarray,
    user_embeddings: dict[str, np.ndarray],
) -> np.ndarray:
    """
    Calculate semantic similarity between each incoming message
    and the receiving user's learned preference representation.
    """
    affinity_scores: list[float] = []

    for position, message in enumerate(
        messages.to_dict(orient="records")
    ):
        user_id = str(
            message.get("user_id", "")
        )

        user_embedding = user_embeddings.get(user_id)

        if user_embedding is None:
            affinity_scores.append(0.0)
            continue

        message_embedding = message_embeddings[position]

        if not np.any(user_embedding):
            affinity_scores.append(0.0)
            continue

        cosine_similarity = float(
            np.dot(
                message_embedding,
                user_embedding,
            )
        )

        normalized_affinity = (
            cosine_similarity + 1.0
        ) / 2.0

        affinity_scores.append(
            clamp_score(normalized_affinity)
        )

    return np.array(
        affinity_scores,
        dtype=np.float32,
    )


def meaningful_event_score(
    row: pd.Series,
) -> float:
    """Return signed historical engagement strength."""
    return calculate_interaction_weight(row)


def retrieve_similar_history(
    dataset: Dataset,
    incoming_content: pd.DataFrame,
    historical_content: pd.DataFrame,
    incoming_embeddings: np.ndarray,
    history_embeddings: np.ndarray,
) -> pd.DataFrame:
    """
    Retrieve similar historical messages for the same user.

    Results are used for routing features and evidence_message_ids.
    """
    history_with_events = build_history_with_events(
        dataset
    ).reset_index(drop=True)

    history_metadata = historical_content.merge(
        history_with_events,
        on="message_id",
        how="left",
        suffixes=("_content", ""),
        validate="one_to_one",
    )

    user_to_indices: dict[str, np.ndarray] = {}

    for user_id, group in history_metadata.groupby(
        "user_id",
        sort=False,
    ):
        user_to_indices[str(user_id)] = (
            group.index.to_numpy()
        )

    output_rows: list[dict[str, Any]] = []

    incoming_messages = dataset.messages.reset_index(
        drop=True
    )

    for incoming_index, incoming_row in (
        incoming_messages.iterrows()
    ):
        user_id = str(incoming_row["user_id"])

        candidate_indices = user_to_indices.get(
            user_id
        )

        if (
            candidate_indices is None
            or len(candidate_indices) == 0
        ):
            output_rows.append(
                {
                    "message_id": incoming_row[
                        "message_id"
                    ],
                    "similar_positive_score": 0.0,
                    "similar_negative_score": 0.0,
                    "evidence_message_ids": "none",
                }
            )
            continue

        candidate_embeddings = (
            history_embeddings[candidate_indices]
        )

        similarities = (
            candidate_embeddings
            @ incoming_embeddings[incoming_index]
        )

        ranked_positions = np.argsort(
            similarities
        )[::-1]

        evidence_ids: list[str] = []
        positive_scores: list[float] = []
        negative_scores: list[float] = []

        for ranked_position in ranked_positions:
            similarity = float(
                similarities[ranked_position]
            )

            if (
                similarity
                < SIMILARITY_EVIDENCE_THRESHOLD
            ):
                break

            history_index = int(
                candidate_indices[ranked_position]
            )

            historical_row = history_metadata.iloc[
                history_index
            ]

            interaction_score = (
                meaningful_event_score(
                    historical_row
                )
            )

            weighted_score = (
                similarity * abs(interaction_score)
            )

            if interaction_score > 0:
                positive_scores.append(
                    weighted_score
                )
            elif interaction_score < 0:
                negative_scores.append(
                    weighted_score
                )

            if abs(interaction_score) >= 0.25:
                evidence_ids.append(
                    str(
                        historical_row[
                            "message_id"
                        ]
                    )
                )

            if (
                len(evidence_ids)
                >= MAX_EVIDENCE_MESSAGES
            ):
                break

        output_rows.append(
            {
                "message_id": incoming_row[
                    "message_id"
                ],
                "similar_positive_score": (
                    max(positive_scores)
                    if positive_scores
                    else 0.0
                ),
                "similar_negative_score": (
                    max(negative_scores)
                    if negative_scores
                    else 0.0
                ),
                "evidence_message_ids": (
                    ";".join(evidence_ids)
                    if evidence_ids
                    else "none"
                ),
            }
        )

    result = pd.DataFrame(output_rows)

    result.to_csv(
        SIMILAR_HISTORY_PATH,
        index=False,
    )

    return result


def build_semantic_personalization_features(
    dataset: Dataset,
    incoming_content: pd.DataFrame,
    historical_content: pd.DataFrame,
    force_embeddings: bool = False,
) -> pd.DataFrame:
    """
    Build embeddings, user preferences and historical evidence.
    """
    incoming_embeddings, history_embeddings = (
        build_or_load_message_embeddings(
            incoming_content=incoming_content,
            historical_content=historical_content,
            force=force_embeddings,
        )
    )

    user_embeddings = (
        build_user_preference_embeddings(
            dataset=dataset,
            history_embeddings=history_embeddings,
            force=force_embeddings,
        )
    )

    affinity_scores = (
        calculate_user_message_affinity(
            messages=dataset.messages,
            message_embeddings=incoming_embeddings,
            user_embeddings=user_embeddings,
        )
    )

    similar_history = retrieve_similar_history(
        dataset=dataset,
        incoming_content=incoming_content,
        historical_content=historical_content,
        incoming_embeddings=incoming_embeddings,
        history_embeddings=history_embeddings,
    )

    semantic_features = pd.DataFrame(
        {
            "message_id": dataset.messages[
                "message_id"
            ].astype(str),
            "user_message_affinity": (
                affinity_scores
            ),
        }
    )

    semantic_features = semantic_features.merge(
        similar_history,
        on="message_id",
        how="left",
        validate="one_to_one",
    )

    semantic_features.to_csv(
        CACHE_DIR / "semantic_features.csv",
        index=False,
    )

    return semantic_features