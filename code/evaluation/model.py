from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    ALLOWED_ACTIONS,
    CACHE_DIR,
    MODELS_DIR,
    OUTPUT_PATH,
)
from data import Dataset
from router import (
    ACTION_TERMS,
    DATE_PATTERN,
    DIRECT_MENTION_PATTERN,
    EVENT_TERMS,
    LOGIN_CODE_PATTERN,
    MONEY_PATTERN,
    PAYMENT_TERMS,
    PROMOTION_TERMS,
    PROMPT_INJECTION_TERMS,
    SPAM_TERMS,
    TIME_PATTERN,
    URL_PATTERN,
    RoutingContext,
    analyze_messages,
    apply_routing_policy,
    calculate_action_required_score,
    calculate_promotion_score,
    calculate_risk_score,
    calculate_urgency_score,
    contains_any,
    extract_domains,
    get_business_context,
    infer_message_type,
    normalize_text,
)


MODEL_PATH = MODELS_DIR / "routing_model.joblib"
TRAINING_FEATURES_PATH = CACHE_DIR / "training_features.csv"
ROUTING_PREDICTIONS_PATH = CACHE_DIR / "routing_predictions.csv"


NUMERIC_FEATURES = [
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
    "forwarded_count",
    "business_verified",
    "domain_match",
    "media_quality",
    "relationship_score",
    "business_engagement_score",
    "promotion_opted_out",
    "group_muted",
    "inside_quiet_hours",
    "notification_fatigue_score",
    "user_engagement_score",
    "user_message_affinity",
    "similar_positive_score",
    "similar_negative_score",
    "history_preference_score",
    "repeated_unwanted_score",
]


CATEGORICAL_FEATURES = [
    "conversation_type",
    "message_type",
    "media_type",
]


def safe_numeric(
    value: Any,
    default: float = 0.0,
) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default

    if not np.isfinite(result):
        return default

    return result


def parse_boolean(value: Any) -> int:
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


def prepare_training_dataset(
    dataset: Dataset,
    final_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build model-training rows from labelled sample_messages.csv.

    The labelled samples do not have cached embeddings or OCR outputs, so
    semantic-history features use neutral defaults. User, group and business
    context is still incorporated from the main dataset.
    """
    samples = dataset.sample_messages.copy()

    required_columns = {
        "message_id",
        "user_id",
        "conversation_type",
        "created_at",
        "message_text",
        "forwarded_count",
        "action",
    }

    missing = required_columns - set(samples.columns)

    if missing:
        raise ValueError(
            "sample_messages.csv is missing required columns: "
            f"{sorted(missing)}"
        )

    actions = set(
        samples["action"]
        .dropna()
        .astype(str)
        .str.lower()
        .unique()
    )

    invalid_actions = actions - ALLOWED_ACTIONS

    if invalid_actions:
        raise ValueError(
            f"Invalid sample actions: {sorted(invalid_actions)}"
        )

    user_context = (
        final_features[
            [
                "user_id",
                "notification_fatigue_score",
                "user_engagement_score",
            ]
        ]
        .drop_duplicates("user_id")
        .set_index("user_id")
    )

    group_context = (
        final_features[
            [
                "user_id",
                "group_id",
                "group_relationship_score",
                "group_muted",
            ]
        ]
        .dropna(subset=["group_id"])
        .drop_duplicates(["user_id", "group_id"])
        .set_index(["user_id", "group_id"])
    )

    business_context = (
        final_features[
            [
                "user_id",
                "business_id",
                "business_engagement_score",
                "promotion_opted_out",
            ]
        ]
        .dropna(subset=["business_id"])
        .drop_duplicates(["user_id", "business_id"])
        .set_index(["user_id", "business_id"])
    )

    personal_context = (
        final_features[
            [
                "user_id",
                "sender_user_id",
                "personal_relationship_score",
            ]
        ]
        .dropna(subset=["sender_user_id"])
        .drop_duplicates(["user_id", "sender_user_id"])
        .set_index(["user_id", "sender_user_id"])
    )

    rows: list[dict[str, Any]] = []

    for sample in samples.to_dict(orient="records"):
        text = normalize_text(sample.get("message_text"))
        conversation_type = normalize_text(
            sample.get("conversation_type")
        ).lower()

        forwarded_count = int(
            safe_numeric(sample.get("forwarded_count"))
        )

        business_verified, domain_match = get_business_context(
            {
                **sample,
                "combined_text": text,
            },
            dataset,
        )

        urgency_score = calculate_urgency_score(
            text=text,
            conversation_type=conversation_type,
        )

        action_required_score = (
            calculate_action_required_score(text)
        )

        promotion_score = calculate_promotion_score(
            text=text,
            conversation_type=conversation_type,
        )

        risk_score = calculate_risk_score(
            text=text,
            conversation_type=conversation_type,
            forwarded_count=forwarded_count,
            business_verified=business_verified,
            domain_matches_business=domain_match,
        )

        message_type = infer_message_type(
            text=text,
            conversation_type=conversation_type,
            forwarded_count=forwarded_count,
            urgency_score=urgency_score,
            promotion_score=promotion_score,
            risk_score=risk_score,
        )

        user_id = str(sample.get("user_id", ""))
        group_id = str(sample.get("group_id", ""))
        business_id = str(sample.get("business_id", ""))
        sender_user_id = str(sample.get("sender_user_id", ""))

        relationship_score = 0.0
        group_muted = 0
        business_engagement_score = 0.0
        promotion_opted_out = 0

        if conversation_type == "group":
            key = (user_id, group_id)

            if key in group_context.index:
                group_row = group_context.loc[key]

                relationship_score = safe_numeric(
                    group_row["group_relationship_score"]
                )

                group_muted = int(
                    safe_numeric(group_row["group_muted"])
                )

        elif conversation_type == "business":
            key = (user_id, business_id)

            if key in business_context.index:
                business_row = business_context.loc[key]

                business_engagement_score = safe_numeric(
                    business_row["business_engagement_score"]
                )

                relationship_score = business_engagement_score

                promotion_opted_out = int(
                    safe_numeric(
                        business_row["promotion_opted_out"]
                    )
                )

        elif conversation_type == "personal":
            key = (user_id, sender_user_id)

            if key in personal_context.index:
                personal_row = personal_context.loc[key]

                relationship_score = safe_numeric(
                    personal_row[
                        "personal_relationship_score"
                    ]
                )

        notification_fatigue_score = 0.0
        user_engagement_score = 0.0

        if user_id in user_context.index:
            user_row = user_context.loc[user_id]

            notification_fatigue_score = safe_numeric(
                user_row["notification_fatigue_score"]
            )

            user_engagement_score = safe_numeric(
                user_row["user_engagement_score"]
            )

        timestamp = pd.to_datetime(
            sample.get("created_at"),
            errors="coerce",
        )

        inside_quiet_hours = 0

        if not pd.isna(timestamp):
            matching_user = dataset.users.loc[
                dataset.users["user_id"]
                .astype(str)
                .eq(user_id)
            ]

            if not matching_user.empty:
                from fusion import inside_quiet_window

                inside_quiet_hours = inside_quiet_window(
                    timestamp,
                    matching_user.iloc[0][
                        "do_not_disturb_window"
                    ],
                )

        domains = extract_domains(text)

        sensitive_request = int(
            bool(LOGIN_CODE_PATTERN.search(text))
            or contains_any(
                text,
                {
                    "password",
                    "pin",
                    "cvv",
                    "bank details",
                    "account number",
                },
            )
        )

        prompt_injection_detected = int(
            contains_any(
                text,
                PROMPT_INJECTION_TERMS,
            )
        )

        media_type = normalize_text(
            sample.get("media_type")
        ).lower()

        if not media_type:
            media_type = "text"

        rows.append(
            {
                "message_id": str(sample["message_id"]),
                "action": str(sample["action"]).lower(),
                "conversation_type": conversation_type,
                "message_type": message_type,
                "media_type": media_type,
                "urgency_score": urgency_score,
                "action_required_score": action_required_score,
                "promotion_score": promotion_score,
                "risk_score": risk_score,
                "direct_mention": int(
                    bool(DIRECT_MENTION_PATTERN.search(text))
                ),
                "deadline_detected": int(
                    bool(
                        DATE_PATTERN.search(text)
                        or TIME_PATTERN.search(text)
                    )
                ),
                "contains_url": int(
                    bool(
                        URL_PATTERN.search(text)
                        or domains
                    )
                ),
                "contains_money": int(
                    bool(MONEY_PATTERN.search(text))
                ),
                "sensitive_request": sensitive_request,
                "prompt_injection_detected": (
                    prompt_injection_detected
                ),
                "repeated_forward": int(
                    forwarded_count >= 3
                ),
                "forwarded_count": forwarded_count,
                "business_verified": int(
                    business_verified
                ),
                "domain_match": int(domain_match),
                "media_quality": 1.0,
                "relationship_score": relationship_score,
                "business_engagement_score": (
                    business_engagement_score
                ),
                "promotion_opted_out": (
                    promotion_opted_out
                ),
                "group_muted": group_muted,
                "inside_quiet_hours": (
                    inside_quiet_hours
                ),
                "notification_fatigue_score": (
                    notification_fatigue_score
                ),
                "user_engagement_score": (
                    user_engagement_score
                ),
                "user_message_affinity": 0.5,
                "similar_positive_score": 0.0,
                "similar_negative_score": 0.0,
                "history_preference_score": 0.0,
                "repeated_unwanted_score": 0.0,
            }
        )

    training = pd.DataFrame(rows)

    TRAINING_FEATURES_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    training.to_csv(
        TRAINING_FEATURES_PATH,
        index=False,
    )

    return training


def build_model_pipeline() -> Pipeline:
    """Create a compact model suitable for the small labelled dataset."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        (
                            "scale",
                            StandardScaler(),
                        )
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=3000,
        random_state=42,
        solver="lbfgs",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def validate_training_labels(
    training: pd.DataFrame,
) -> None:
    counts = training["action"].value_counts()

    missing_classes = ALLOWED_ACTIONS - set(counts.index)

    if missing_classes:
        raise ValueError(
            "Training labels do not include all routing actions: "
            f"{sorted(missing_classes)}"
        )

    too_small = counts[counts.lt(2)]

    if not too_small.empty:
        raise ValueError(
            "Each routing action requires at least two samples. "
            f"Insufficient classes: {too_small.to_dict()}"
        )


def evaluate_model(
    pipeline: Pipeline,
    training: pd.DataFrame,
) -> dict[str, Any]:
    """
    Evaluate with leave-one-out cross-validation.

    With only 30 labels this is a diagnostic, not a reliable estimate of
    production performance.
    """
    X = training[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]

    y = training["action"]

    loo = LeaveOneOut()

    predictions = cross_val_predict(
        pipeline,
        X,
        y,
        cv=loo,
        method="predict",
    )

    accuracy = float(
        accuracy_score(y, predictions)
    )

    report = classification_report(
        y,
        predictions,
        labels=sorted(ALLOWED_ACTIONS),
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "predictions": predictions,
    }


def train_routing_model(
    training: pd.DataFrame,
) -> tuple[Pipeline, dict[str, Any]]:
    validate_training_labels(training)

    pipeline = build_model_pipeline()

    evaluation = evaluate_model(
        pipeline=pipeline,
        training=training,
    )

    X = training[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]

    y = training["action"]

    pipeline.fit(X, y)

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        pipeline,
        MODEL_PATH,
    )

    return pipeline, evaluation


def build_reason(
    row: pd.Series,
    final_action: str,
    policy_reason: str,
) -> str:
    """Create a concise human-readable explanation."""
    if row["risk_score"] >= 0.80:
        return (
            "Muted because the message contains strong scam, "
            "credential-request, or unsafe-link signals."
        )

    if row["prompt_injection_detected"] >= 1:
        return (
            "The embedded routing instruction was ignored; the "
            "decision uses message risk and user context only."
        )

    if (
        final_action == "notify"
        and row["urgency_score"] >= 0.70
    ):
        return (
            "Notified because the message is time-sensitive and "
            "requires immediate attention."
        )

    if (
        final_action == "notify"
        and row["direct_mention"] >= 1
    ):
        return (
            "Notified because the user was directly mentioned in "
            "an actionable message."
        )

    if (
        final_action == "digest"
        and row["relationship_score"] >= 0.75
    ):
        return (
            "Added to the digest because the sender is important "
            "to the user, although the message is not urgent."
        )

    if (
        final_action == "mute"
        and row["promotion_opted_out"] >= 1
    ):
        return (
            "Muted because the user has opted out of promotions "
            "from this business."
        )

    if (
        final_action == "digest"
        and row["inside_quiet_hours"] >= 1
    ):
        return (
            "Added to the digest because it arrived during the "
            "user's quiet hours and was not urgent enough to interrupt."
        )

    if (
        final_action == "mute"
        and row["repeated_unwanted_score"] >= 0.70
    ):
        return (
            "Muted because similar messages were repeatedly "
            "dismissed or negatively received."
        )

    if policy_reason and (
        "no policy adjustment" not in policy_reason.lower()
    ):
        return policy_reason

    if final_action == "notify":
        return (
            "Notified because the model found strong urgency, "
            "relevance, or action-required signals."
        )

    if final_action == "digest":
        return (
            "Added to the digest because the message is relevant "
            "but does not justify an immediate interruption."
        )

    if (
        final_action == "mute"
        and row["message_type"] == "urgent"
    ):
        return (
            "Muted because suspicious content or strong negative "
            "engagement signals outweighed the urgency indicators."
        )

    return (
        "Muted because the message has low relevance or strong "
        "negative engagement signals."
    )


def predict_routes(
    model: Pipeline,
    final_features: pd.DataFrame,
) -> pd.DataFrame:
    """Predict actions, apply policy overrides, and create output rows."""
    X = final_features[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]

    probabilities = model.predict_proba(X)

    class_names = list(
        model.named_steps["classifier"].classes_
    )

    output_rows: list[dict[str, Any]] = []

    for index, row in final_features.iterrows():
        probability_map = {
            action: float(probabilities[index, position])
            for position, action in enumerate(class_names)
        }

        for action in ALLOWED_ACTIONS:
            probability_map.setdefault(action, 0.0)

        effective_urgency = safe_numeric(
            row["urgency_score"]
        )

        safe_urgent_label = (
            row["message_type"] == "urgent"
            and safe_numeric(row["risk_score"]) < 0.55
            and safe_numeric(
                row["prompt_injection_detected"]
            ) == 0
        )

        if safe_urgent_label:
            effective_urgency = max(
                effective_urgency,
                0.70,
            )

        context = RoutingContext(
            risk_score=safe_numeric(
                row["risk_score"]
            ),
            urgency_score=effective_urgency,
            relationship_score=safe_numeric(
                row["relationship_score"]
            ),
            direct_mention=bool(
                safe_numeric(row["direct_mention"])
            ),
            explicitly_blocked=False,
            is_promotion=bool(
                row["message_type"]
                in {"promotion", "spam"}
            ),
            promotion_opted_out=bool(
                safe_numeric(
                    row["promotion_opted_out"]
                )
            ),
            inside_quiet_hours=bool(
                safe_numeric(
                    row["inside_quiet_hours"]
                )
            ),
            repeated_unwanted_score=safe_numeric(
                row["repeated_unwanted_score"]
            ),
            group_muted=bool(
                safe_numeric(row["group_muted"])
            ),
        )

        decision = apply_routing_policy(
            probabilities=probability_map,
            context=context,
        )

        final_probability = probability_map.get(
            decision.action,
            0.0,
        )

        if decision.action != decision.model_action:
            confidence = max(
                final_probability,
                0.82,
            )
        else:
            confidence = final_probability

        confidence = float(
            np.clip(confidence, 0.50, 0.99)
        )

        reason = build_reason(
            row=row,
            final_action=decision.action,
            policy_reason=decision.policy_reason,
        )

        evidence_ids = str(
            row.get(
                "evidence_message_ids",
                "none",
            )
        )

        if not evidence_ids or evidence_ids == "nan":
            evidence_ids = "none"

        output_rows.append(
            {
                "message_id": str(row["message_id"]),
                "action": decision.action,
                "message_type": str(
                    row["message_type"]
                ),
                "reason": reason,
                "confidence": round(
                    confidence,
                    4,
                ),
                "evidence_message_ids": evidence_ids,
                "model_action": decision.model_action,
                "policy_reason": decision.policy_reason,
                "probability_notify": round(
                    probability_map["notify"],
                    6,
                ),
                "probability_digest": round(
                    probability_map["digest"],
                    6,
                ),
                "probability_mute": round(
                    probability_map["mute"],
                    6,
                ),
            }
        )

    predictions = pd.DataFrame(output_rows)

    predictions.to_csv(
        ROUTING_PREDICTIONS_PATH,
        index=False,
    )

    final_output = predictions[
        [
            "message_id",
            "action",
            "message_type",
            "reason",
            "confidence",
            "evidence_message_ids",
        ]
    ].copy()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    final_output.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    return predictions


def run_final_routing_stage(
    dataset: Dataset,
    final_features: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    """Train, evaluate, predict, apply policies, and write output.csv."""
    training = prepare_training_dataset(
        dataset=dataset,
        final_features=final_features,
    )

    model, evaluation = train_routing_model(
        training=training,
    )

    predictions = predict_routes(
        model=model,
        final_features=final_features,
    )

    return training, predictions, evaluation
