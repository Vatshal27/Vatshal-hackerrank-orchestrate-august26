from __future__ import annotations
from router import analyze_messages
from config import CACHE_DIR
from data import (
    build_dataset_lookups,
    prepare_dataset,
    print_dataset_summary,
)
import pandas as pd
from pathlib import Path
from features import (
    build_relationship_features,
    build_semantic_personalization_features,
)
from media import save_initial_content_tables
from fusion import build_final_feature_table
from model import run_final_routing_stage

def main() -> None:
    print("=" * 70)
    print("WhatsApp Personalized Notification Router")
    print("=" * 70)

    # ---------------------------------------------------------
    # 1. Load and validate the complete dataset
    # ---------------------------------------------------------
    print("\n[1/6] Loading dataset...")

    dataset = prepare_dataset(
        check_media_files=True,
    )

    print_dataset_summary(dataset)

    # ---------------------------------------------------------
    # 2. Build lookup dictionaries
    # ---------------------------------------------------------
    print("\n[2/6] Building dataset lookups...")
    print("=" * 64)

    lookups = build_dataset_lookups(dataset)

    for name, lookup in lookups.items():
        print(f"{name:<20} {len(lookup):>6}")

    # ---------------------------------------------------------
    # 3. Load cached OCR/transcripts and build combined content
    # ---------------------------------------------------------
    print("\n[3/6] Building multimodal content tables...")

    incoming_content, historical_content = (
        save_initial_content_tables(dataset)
    )

    print(
        "Incoming content rows    : "
        f"{len(incoming_content)}"
    )

    print(
        "Historical content rows  : "
        f"{len(historical_content)}"
    )

    incoming_with_content = int(
        incoming_content["content_available"].sum()
    )

    historical_with_content = int(
        historical_content["content_available"].sum()
    )

    print(
        "Incoming usable content  : "
        f"{incoming_with_content}/{len(incoming_content)}"
    )

    print(
        "Historical usable content: "
        f"{historical_with_content}/{len(historical_content)}"
    )

    # ---------------------------------------------------------
    # 4. Build personal and group relationship profiles
    # ---------------------------------------------------------
    print("\n[4/6] Building relationship profiles...")

    personal_relationships, group_relationships = (
        build_relationship_features(dataset)
    )

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    personal_relationships.to_csv(
        CACHE_DIR / "personal_relationships.csv",
        index=False,
    )

    group_relationships.to_csv(
        CACHE_DIR / "group_relationships.csv",
        index=False,
    )

    print(
        "Personal relationship profiles: "
        f"{len(personal_relationships)}"
    )

    print(
        "Group relationship profiles   : "
        f"{len(group_relationships)}"
    )

    # ---------------------------------------------------------
    # 5. Build multilingual embeddings and personalization
    # ---------------------------------------------------------
    print(
        "\n[5/6] Building semantic personalization features..."
    )
    
    print("\n[6/6] Analysing message meaning and risk...")

    message_analysis = analyze_messages(
        dataset=dataset,
        incoming_content=incoming_content,
    )

    print(
        "Message analysis rows          : "
        f"{len(message_analysis)}"
    )

    print("\nPredicted message types:")

    print(
        message_analysis["message_type"]
        .value_counts()
        .to_string()
    )

    high_risk_count = int(
        message_analysis["risk_score"]
        .ge(0.80)
        .sum()
    )

    high_urgency_count = int(
        message_analysis["urgency_score"]
        .ge(0.70)
        .sum()
    )

    action_required_count = int(
        message_analysis["action_required_score"]
        .ge(0.50)
        .sum()
    )

    print(
        "\nHigh-risk messages             : "
        f"{high_risk_count}"
    )

    print(
        "High-urgency messages          : "
        f"{high_urgency_count}"
    )

    print(
        "Action-required messages       : "
        f"{action_required_count}"
    )

    semantic_features = (
        build_semantic_personalization_features(
            dataset=dataset,
            incoming_content=incoming_content,
            historical_content=historical_content,
            force_embeddings=False,
        )
    )

    average_affinity = float(
        semantic_features[
            "user_message_affinity"
        ].mean()
    )

    evidence_count = int(
        semantic_features[
            "evidence_message_ids"
        ]
        .fillna("none")
        .ne("none")
        .sum()
    )

    positive_history_count = int(
        semantic_features[
            "similar_positive_score"
        ]
        .fillna(0)
        .gt(0)
        .sum()
    )

    negative_history_count = int(
        semantic_features[
            "similar_negative_score"
        ]
        .fillna(0)
        .gt(0)
        .sum()
    )

    print(
        "Semantic feature rows          : "
        f"{len(semantic_features)}"
    )

    print(
        "Average user-message affinity : "
        f"{average_affinity:.3f}"
    )

    print(
        "Messages with evidence         : "
        f"{evidence_count}"
    )

    print(
        "Messages with positive history : "
        f"{positive_history_count}"
    )

    print(
        "Messages with negative history : "
        f"{negative_history_count}"
    )

    print("\nGenerated cache files:")

    generated_files = [
        CACHE_DIR / "image_ocr.csv",
        CACHE_DIR / "voice_transcripts.csv",
        CACHE_DIR / "incoming_content.csv",
        CACHE_DIR / "history_content.csv",
        CACHE_DIR / "personal_relationships.csv",
        CACHE_DIR / "group_relationships.csv",
        CACHE_DIR / "incoming_embeddings.npy",
        CACHE_DIR / "history_embeddings.npy",
        CACHE_DIR / "user_preference_embeddings.npz",
        CACHE_DIR / "similar_history.csv",
        CACHE_DIR / "semantic_features.csv",
    ]

    for file_path in generated_files:
        status = "exists" if file_path.exists() else "missing"
        print(f"- [{status}] {file_path}")

    print("\n[7/8] Building final feature table...")

    final_features = build_final_feature_table(
        dataset=dataset,
        message_analysis=message_analysis,
        semantic_features=semantic_features,
        personal_relationships=personal_relationships,
        group_relationships=group_relationships,
    )

    print(
        "Final feature rows           : "
        f"{len(final_features)}"
    )

    print(
        "Final feature columns        : "
        f"{len(final_features.columns)}"
    )

    print("\n[8/8] Training and running final router...")

    training, predictions, evaluation = (
        run_final_routing_stage(
            dataset=dataset,
            final_features=final_features,
        )
    )

    print(
        "Training rows                : "
        f"{len(training)}"
    )

    print(
        "Prediction rows              : "
        f"{len(predictions)}"
    )

    print(
        "Leave-one-out accuracy       : "
        f"{evaluation['accuracy']:.4f}"
    )

    print("\nFinal action distribution:")
    print(
        predictions["action"]
        .value_counts()
        .to_string()
    )

    print("\nMessage types by action:")
    print(
        pd.crosstab(
            predictions["message_type"],
            predictions["action"],
        ).to_string()
    )

    print("\n" + "=" * 70)
    print("Complete routing pipeline finished successfully.")
    print("Output written to dataset/output.csv")
    print("=" * 70)


if __name__ == "__main__":
    main()