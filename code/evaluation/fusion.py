from __future__ import annotations

from datetime import time
from typing import Any

import numpy as np
import pandas as pd

from config import CACHE_DIR
from data import Dataset


FINAL_FEATURES_PATH = CACHE_DIR / "final_features.csv"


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


def clamp(value: float) -> float:
    """Clamp a score to the range [0, 1]."""
    return max(0.0, min(1.0, float(value)))


def parse_boolean(value: Any) -> int:
    """Convert common boolean representations to 0 or 1."""
    if isinstance(value, bool):
        return int(value)

    text = str(value).strip().lower()

    if text in {"1", "true", "yes", "y"}:
        return 1

    if text in {"0", "false", "no", "n", "", "nan", "none"}:
        return 0

    try:
        return int(float(value) > 0)
    except (TypeError, ValueError):
        return 0


def parse_clock(value: str) -> time | None:
    """Parse HH:MM into a time object."""
    try:
        hour_text, minute_text = value.strip().split(":", maxsplit=1)
        return time(
            hour=int(hour_text),
            minute=int(minute_text),
        )
    except (AttributeError, TypeError, ValueError):
        return None


def inside_quiet_window(
    created_at: Any,
    quiet_window: Any,
) -> int:
    """
    Return 1 when a message timestamp falls inside the user's
    do-not-disturb window.

    Windows crossing midnight, such as 22:00-07:00, are supported.
    """
    timestamp = pd.to_datetime(
        created_at,
        errors="coerce",
    )

    if pd.isna(timestamp):
        return 0

    window = str(quiet_window).strip()

    if not window or window.lower() in {"nan", "none"}:
        return 0

    try:
        start_text, end_text = window.split("-", maxsplit=1)
    except ValueError:
        return 0

    start = parse_clock(start_text)
    end = parse_clock(end_text)

    if start is None or end is None:
        return 0

    current = timestamp.time()

    if start <= end:
        return int(start <= current < end)

    return int(current >= start or current < end)


def build_user_behavior_features(
    users: pd.DataFrame,
) -> pd.DataFrame:
    """Build stable user-level engagement and dismissal features."""
    result = users.copy()

    for column in [
        "messages_opened_30d",
        "messages_replied_30d",
        "notifications_dismissed_30d",
        "messages_reported_30d",
    ]:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        ).fillna(0.0)

    total_interactions = (
        result["messages_opened_30d"]
        + result["messages_replied_30d"]
        + result["notifications_dismissed_30d"]
        + result["messages_reported_30d"]
    ).clip(lower=1.0)

    result["user_open_rate"] = (
        result["messages_opened_30d"]
        / total_interactions
    ).clip(0.0, 1.0)

    result["user_reply_rate"] = (
        result["messages_replied_30d"]
        / total_interactions
    ).clip(0.0, 1.0)

    result["user_dismissal_rate"] = (
        result["notifications_dismissed_30d"]
        / total_interactions
    ).clip(0.0, 1.0)

    result["user_report_rate"] = (
        result["messages_reported_30d"]
        / total_interactions
    ).clip(0.0, 1.0)

    result["user_engagement_score"] = (
        0.48 * result["user_open_rate"]
        + 0.37 * result["user_reply_rate"]
        - 0.10 * result["user_dismissal_rate"]
        - 0.05 * result["user_report_rate"]
    ).clip(0.0, 1.0)

    return result[
        [
            "user_id",
            "do_not_disturb_window",
            "messages_opened_30d",
            "messages_replied_30d",
            "notifications_dismissed_30d",
            "messages_reported_30d",
            "user_open_rate",
            "user_reply_rate",
            "user_dismissal_rate",
            "user_report_rate",
            "user_engagement_score",
        ]
    ]


def build_notification_fatigue_features(
    daily_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build recent notification-load features per user.

    The most recent seven available dates for each user are used.
    """
    summary = daily_summary.copy()

    summary["date"] = pd.to_datetime(
        summary["date"],
        errors="coerce",
    )

    summary["notifications_sent"] = pd.to_numeric(
        summary["notifications_sent"],
        errors="coerce",
    ).fillna(0.0)

    summary["notifications_dismissed"] = pd.to_numeric(
        summary["notifications_dismissed"],
        errors="coerce",
    ).fillna(0.0)

    summary = summary.dropna(subset=["date"])

    rows: list[dict[str, Any]] = []

    for user_id, group in summary.groupby(
        "user_id",
        sort=False,
    ):
        recent = group.sort_values(
            "date"
        ).tail(7)

        sent_7d = float(
            recent["notifications_sent"].sum()
        )

        dismissed_7d = float(
            recent["notifications_dismissed"].sum()
        )

        active_days = max(len(recent), 1)

        average_daily_notifications = (
            sent_7d / active_days
        )

        dismissal_rate_7d = (
            dismissed_7d / sent_7d
            if sent_7d > 0
            else 0.0
        )

        volume_pressure = clamp(
            average_daily_notifications / 12.0
        )

        fatigue_score = clamp(
            0.58 * volume_pressure
            + 0.42 * dismissal_rate_7d
        )

        rows.append(
            {
                "user_id": str(user_id),
                "notifications_sent_7d": sent_7d,
                "notifications_dismissed_7d": dismissed_7d,
                "average_daily_notifications_7d": (
                    average_daily_notifications
                ),
                "notification_dismissal_rate_7d": clamp(
                    dismissal_rate_7d
                ),
                "notification_fatigue_score": fatigue_score,
            }
        )

    return pd.DataFrame(rows)


def build_business_features(
    business_history: pd.DataFrame,
) -> pd.DataFrame:
    """Build user-business engagement and promotion preference features."""
    history = business_history.copy()

    numeric_columns = [
        "activity_count_180d",
        "messages_opened_30d",
        "messages_dismissed_30d",
        "messages_replied_30d",
    ]

    for column in numeric_columns:
        history[column] = pd.to_numeric(
            history[column],
            errors="coerce",
        ).fillna(0.0)

    total = (
        history["messages_opened_30d"]
        + history["messages_dismissed_30d"]
        + history["messages_replied_30d"]
    ).clip(lower=1.0)

    open_rate = (
        history["messages_opened_30d"] / total
    ).clip(0.0, 1.0)

    reply_rate = (
        history["messages_replied_30d"] / total
    ).clip(0.0, 1.0)

    dismissal_rate = (
        history["messages_dismissed_30d"] / total
    ).clip(0.0, 1.0)

    activity_strength = (
        history["activity_count_180d"] / 12.0
    ).clip(0.0, 1.0)

    history["business_engagement_score"] = (
        0.40 * open_rate
        + 0.35 * reply_rate
        + 0.20 * activity_strength
        - 0.15 * dismissal_rate
    ).clip(0.0, 1.0)

    history["allows_promotions"] = (
        history["allows_promotions"]
        .map(parse_boolean)
        .astype(int)
    )

    opted_out_by_date = (
        history["promotions_opted_out_at"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace({"nan": ""})
        .ne("")
        .astype(int)
    )

    history["promotion_opted_out"] = (
        (history["allows_promotions"].eq(0))
        | opted_out_by_date.eq(1)
    ).astype(int)

    history["business_history_known"] = 1

    return history[
        [
            "user_id",
            "business_id",
            "activity_count_180d",
            "messages_opened_30d",
            "messages_dismissed_30d",
            "messages_replied_30d",
            "business_engagement_score",
            "allows_promotions",
            "promotion_opted_out",
            "business_history_known",
        ]
    ].rename(
        columns={
            "messages_opened_30d": (
                "business_messages_opened_30d"
            ),
            "messages_dismissed_30d": (
                "business_messages_dismissed_30d"
            ),
            "messages_replied_30d": (
                "business_messages_replied_30d"
            ),
        }
    )


def add_relationship_features(
    features: pd.DataFrame,
    personal_relationships: pd.DataFrame,
    group_relationships: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the appropriate personal or group relationship score."""
    result = features.copy()

    personal = personal_relationships.copy()
    personal = personal.rename(
        columns={
            "relationship_score": (
                "personal_relationship_score"
            ),
            "open_rate": "personal_open_rate",
            "reply_rate": "personal_reply_rate",
            "dismissal_rate": (
                "personal_dismissal_rate"
            ),
            "report_rate": "personal_report_rate",
            "interaction_count": (
                "personal_interaction_count"
            ),
        }
    )

    group = group_relationships.copy()
    group = group.rename(
        columns={
            "relationship_score": (
                "group_relationship_score"
            ),
            "read_rate": "group_read_rate",
            "reply_strength": (
                "group_reply_strength"
            ),
            "participation_strength": (
                "group_participation_strength"
            ),
            "dismissal_rate": (
                "group_dismissal_rate"
            ),
        }
    )

    result = result.merge(
        personal,
        on=["user_id", "sender_user_id"],
        how="left",
        validate="many_to_one",
    )

    result = result.merge(
        group,
        on=["user_id", "group_id"],
        how="left",
        validate="many_to_one",
    )

    result["relationship_score"] = np.select(
        [
            result["conversation_type"].eq("personal"),
            result["conversation_type"].eq("group"),
            result["conversation_type"].eq("business"),
        ],
        [
            result["personal_relationship_score"],
            result["group_relationship_score"],
            result["business_engagement_score"],
        ],
        default=0.0,
    )

    result["relationship_score"] = pd.to_numeric(
        result["relationship_score"],
        errors="coerce",
    ).fillna(0.0).clip(0.0, 1.0)

    return result


def build_final_feature_table(
    dataset: Dataset,
    message_analysis: pd.DataFrame,
    semantic_features: pd.DataFrame,
    personal_relationships: pd.DataFrame,
    group_relationships: pd.DataFrame,
) -> pd.DataFrame:
    """Build one unified feature row per incoming message."""
    messages = dataset.messages.copy()

    messages["message_id"] = (
        messages["message_id"].astype(str)
    )

    analysis = message_analysis.copy()
    analysis["message_id"] = (
        analysis["message_id"].astype(str)
    )

    semantics = semantic_features.copy()
    semantics["message_id"] = (
        semantics["message_id"].astype(str)
    )

    features = messages.merge(
        analysis,
        on="message_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_analysis"),
    )

    features = features.merge(
        semantics,
        on="message_id",
        how="left",
        validate="one_to_one",
    )

    user_behavior = build_user_behavior_features(
        dataset.users
    )

    features = features.merge(
        user_behavior,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    fatigue = build_notification_fatigue_features(
        dataset.daily_notification_summary
    )

    features = features.merge(
        fatigue,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    business_features = build_business_features(
        dataset.user_business_history
    )

    features = features.merge(
        business_features,
        on=["user_id", "business_id"],
        how="left",
        validate="many_to_one",
    )

    features = add_relationship_features(
        features=features,
        personal_relationships=personal_relationships,
        group_relationships=group_relationships,
    )

    features["inside_quiet_hours"] = [
        inside_quiet_window(created_at, quiet_window)
        for created_at, quiet_window in zip(
            features["created_at"],
            features["do_not_disturb_window"],
        )
    ]

    features["is_personal"] = (
        features["conversation_type"]
        .eq("personal")
        .astype(int)
    )

    features["is_group"] = (
        features["conversation_type"]
        .eq("group")
        .astype(int)
    )

    features["is_business"] = (
        features["conversation_type"]
        .eq("business")
        .astype(int)
    )

    features["is_promotion"] = (
        features["message_type"]
        .eq("promotion")
        .astype(int)
    )

    features["is_scam"] = (
        features["message_type"]
        .eq("scam")
        .astype(int)
    )

    features["is_urgent"] = (
        features["message_type"]
        .eq("urgent")
        .astype(int)
    )

    features["is_event"] = (
        features["message_type"]
        .eq("event")
        .astype(int)
    )

    features["is_payment"] = (
        features["message_type"]
        .eq("payment")
        .astype(int)
    )

    features["history_preference_score"] = (
        pd.to_numeric(
            features["similar_positive_score"],
            errors="coerce",
        ).fillna(0.0)
        - pd.to_numeric(
            features["similar_negative_score"],
            errors="coerce",
        ).fillna(0.0)
    ).clip(-1.0, 1.0)

    features["repeated_unwanted_score"] = (
        0.50 * pd.to_numeric(
            features["similar_negative_score"],
            errors="coerce",
        ).fillna(0.0).clip(0.0, 1.0)
        + 0.30 * pd.to_numeric(
            features["user_dismissal_rate"],
            errors="coerce",
        ).fillna(0.0).clip(0.0, 1.0)
        + 0.20 * pd.to_numeric(
            features["notification_fatigue_score"],
            errors="coerce",
        ).fillna(0.0).clip(0.0, 1.0)
    ).clip(0.0, 1.0)

    numeric_defaults = {
        "urgency_score": 0.0,
        "action_required_score": 0.0,
        "promotion_score": 0.0,
        "risk_score": 0.0,
        "direct_mention": 0,
        "deadline_detected": 0,
        "contains_url": 0,
        "contains_money": 0,
        "sensitive_request": 0,
        "prompt_injection_detected": 0,
        "repeated_forward": 0,
        "forwarded_count": 0,
        "business_verified": 0,
        "domain_match": 1,
        "media_quality": 1.0,
        "user_message_affinity": 0.5,
        "similar_positive_score": 0.0,
        "similar_negative_score": 0.0,
        "messages_opened_30d": 0.0,
        "messages_replied_30d": 0.0,
        "notifications_dismissed_30d": 0.0,
        "messages_reported_30d": 0.0,
        "user_open_rate": 0.0,
        "user_reply_rate": 0.0,
        "user_dismissal_rate": 0.0,
        "user_report_rate": 0.0,
        "user_engagement_score": 0.0,
        "notifications_sent_7d": 0.0,
        "notifications_dismissed_7d": 0.0,
        "average_daily_notifications_7d": 0.0,
        "notification_dismissal_rate_7d": 0.0,
        "notification_fatigue_score": 0.0,
        "activity_count_180d": 0.0,
        "business_messages_opened_30d": 0.0,
        "business_messages_dismissed_30d": 0.0,
        "business_messages_replied_30d": 0.0,
        "business_engagement_score": 0.0,
        "allows_promotions": 0,
        "promotion_opted_out": 0,
        "business_history_known": 0,
        "relationship_score": 0.0,
        "personal_relationship_score": 0.0,
        "group_relationship_score": 0.0,
        "personal_open_rate": 0.0,
        "personal_reply_rate": 0.0,
        "personal_dismissal_rate": 0.0,
        "personal_report_rate": 0.0,
        "personal_interaction_count": 0.0,
        "group_read_rate": 0.0,
        "group_reply_strength": 0.0,
        "group_participation_strength": 0.0,
        "group_dismissal_rate": 0.0,
        "group_muted": 0,
        "user_is_admin": 0,
    }

    for column, default in numeric_defaults.items():
        if column not in features.columns:
            features[column] = default

        features[column] = pd.to_numeric(
            features[column],
            errors="coerce",
        ).fillna(default)

    features["evidence_message_ids"] = (
        features["evidence_message_ids"]
        .fillna("none")
        .astype(str)
    )

    features["message_type"] = (
        features["message_type"]
        .fillna("unknown")
        .astype(str)
    )

    features["created_at"] = pd.to_datetime(
        features["created_at"],
        errors="coerce",
    ).astype(str)

    preferred_columns = [
        "message_id",
        "user_id",
        "conversation_type",
        "group_id",
        "business_id",
        "sender_user_id",
        "created_at",
        "media_type",
        "forwarded_count",
        "message_type",
        "urgency_score",
        "action_required_score",
        "promotion_score",
        "risk_score",
        "direct_mention",
        "deadline_detected",
        "contains_url",
        "contains_money",
        "sensitive_request",
        "prompt_injection_detected",
        "repeated_forward",
        "business_verified",
        "domain_match",
        "media_quality",
        "user_message_affinity",
        "similar_positive_score",
        "similar_negative_score",
        "history_preference_score",
        "evidence_message_ids",
        "relationship_score",
        "personal_relationship_score",
        "group_relationship_score",
        "business_engagement_score",
        "personal_open_rate",
        "personal_reply_rate",
        "personal_dismissal_rate",
        "personal_report_rate",
        "personal_interaction_count",
        "group_read_rate",
        "group_reply_strength",
        "group_participation_strength",
        "group_dismissal_rate",
        "group_muted",
        "user_is_admin",
        "activity_count_180d",
        "business_messages_opened_30d",
        "business_messages_dismissed_30d",
        "business_messages_replied_30d",
        "allows_promotions",
        "promotion_opted_out",
        "business_history_known",
        "messages_opened_30d",
        "messages_replied_30d",
        "notifications_dismissed_30d",
        "messages_reported_30d",
        "user_open_rate",
        "user_reply_rate",
        "user_dismissal_rate",
        "user_report_rate",
        "user_engagement_score",
        "notifications_sent_7d",
        "notifications_dismissed_7d",
        "average_daily_notifications_7d",
        "notification_dismissal_rate_7d",
        "notification_fatigue_score",
        "inside_quiet_hours",
        "repeated_unwanted_score",
        "is_personal",
        "is_group",
        "is_business",
        "is_promotion",
        "is_scam",
        "is_urgent",
        "is_event",
        "is_payment",
    ]

    final_features = features[
        preferred_columns
    ].copy()

    if len(final_features) != len(dataset.messages):
        raise ValueError(
            "Final feature row count does not match incoming messages."
        )

    if final_features["message_id"].duplicated().any():
        duplicates = final_features.loc[
            final_features["message_id"].duplicated(),
            "message_id",
        ].tolist()

        raise ValueError(
            f"Duplicate message IDs in final features: {duplicates}"
        )

    final_features.to_csv(
        FINAL_FEATURES_PATH,
        index=False,
    )

    return final_features


def load_cached_inputs() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load the four cached tables required for feature fusion."""
    required_paths = {
        "message_analysis": CACHE_DIR / "message_analysis.csv",
        "semantic_features": CACHE_DIR / "semantic_features.csv",
        "personal_relationships": (
            CACHE_DIR / "personal_relationships.csv"
        ),
        "group_relationships": (
            CACHE_DIR / "group_relationships.csv"
        ),
    }

    missing = [
        str(path)
        for path in required_paths.values()
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing required cache files:\n"
            + "\n".join(missing)
        )

    return (
        pd.read_csv(required_paths["message_analysis"]),
        pd.read_csv(required_paths["semantic_features"]),
        pd.read_csv(required_paths["personal_relationships"]),
        pd.read_csv(required_paths["group_relationships"]),
    )
