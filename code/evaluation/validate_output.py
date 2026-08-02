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

    errors = []

    if len(output) != 110:
        errors.append(
            f"Expected 110 rows, found {len(output)}."
        )

    if output.columns.tolist() != EXPECTED_COLUMNS:
        errors.append(
            "Unexpected columns: "
            f"{output.columns.tolist()}"
        )

    if not output["message_id"].is_unique:
        errors.append("message_id values are not unique.")

    invalid_actions = set(output["action"]) - ALLOWED_ACTIONS

    if invalid_actions:
        errors.append(
            f"Invalid actions found: {sorted(invalid_actions)}"
        )

    if output["confidence"].isna().any():
        errors.append("Missing confidence values detected.")

    if not output["confidence"].between(0, 1).all():
        errors.append(
            "Confidence values must remain between 0 and 1."
        )

    if output.isna().any().any():
        missing = output.isna().sum()
        errors.append(
            "Missing values detected:\n"
            f"{missing[missing > 0]}"
        )

    scam_rows = output[
        output["message_type"] == "scam"
    ]

    unsafe_scam_actions = scam_rows[
        scam_rows["action"] != "mute"
    ]

    if not unsafe_scam_actions.empty:
        errors.append(
            "Some scam messages were not muted:\n"
            + unsafe_scam_actions[
                ["message_id", "action"]
            ].to_string(index=False)
        )

    if errors:
        print("Output validation failed:\n")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("Output validation passed.")
    print(f"Rows: {len(output)}")
    print("\nAction distribution:")
    print(output["action"].value_counts().to_string())
    print("\nMessage type distribution:")
    print(output["message_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
