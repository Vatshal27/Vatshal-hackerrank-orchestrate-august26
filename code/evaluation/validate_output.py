from pathlib import Path

import pandas as pd


OUTPUT_PATH = Path("dataset/output.csv")

EXPECTED_COLUMNS = [
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
]

ALLOWED_ACTIONS = {"notify", "digest", "mute"}


def main() -> None:
    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing output file: {OUTPUT_PATH}"
        )

    output = pd.read_csv(OUTPUT_PATH)
    errors: list[str] = []

    if len(output) != 110:
        errors.append(
            f"Expected 110 rows, found {len(output)}."
        )

    if output.columns.tolist() != EXPECTED_COLUMNS:
        errors.append(
            f"Unexpected columns: {output.columns.tolist()}"
        )

    if not output["message_id"].is_unique:
        errors.append("message_id values are not unique.")

    invalid_actions = (
        set(output["action"].dropna())
        - ALLOWED_ACTIONS
    )

    if invalid_actions:
        errors.append(
            f"Invalid actions: {sorted(invalid_actions)}"
        )

    confidence = pd.to_numeric(
        output["confidence"],
        errors="coerce",
    )

    if confidence.isna().any():
        errors.append(
            "Invalid or missing confidence values."
        )
    elif not confidence.between(0, 1).all():
        errors.append(
            "Confidence values must be between 0 and 1."
        )

    if output.isna().any().any():
        errors.append(
            "Missing values detected in output."
        )

    unsafe_scams = output.loc[
        output["message_type"].eq("scam")
        & ~output["action"].eq("mute")
    ]

    if not unsafe_scams.empty:
        errors.append(
            "Some scam messages were not muted."
        )

    if errors:
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("Output validation passed.")
    print(f"Rows: {len(output)}")
    print(output["action"].value_counts())


if __name__ == "__main__":
    main()
