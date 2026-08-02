from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    CACHE_DIR,
    DATASET_DIR,
    MEDIA_DIR,
    WHISPER_MODEL_SIZE,
)
from data import Dataset


WHITESPACE_PATTERN = re.compile(r"\s+")

IMAGE_CACHE_PATH = CACHE_DIR / "image_ocr.csv"
VOICE_CACHE_PATH = CACHE_DIR / "voice_transcripts.csv"


def normalize_text(value: Any) -> str:
    """Normalize whitespace while preserving useful message symbols."""
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text or text.lower() == "nan":
        return ""

    return WHITESPACE_PATTERN.sub(" ", text)


def resolve_media_path(raw_path: Any) -> Path | None:
    """Resolve media paths stored in the CSV files."""
    path_text = normalize_text(raw_path)

    if not path_text:
        return None

    raw_candidate = Path(path_text)

    possible_paths = [
        raw_candidate,
        DATASET_DIR / raw_candidate,
        MEDIA_DIR / raw_candidate,
        MEDIA_DIR / "images" / raw_candidate.name,
        MEDIA_DIR / "audio" / raw_candidate.name,
    ]

    for path in possible_paths:
        if path.exists():
            return path.resolve()

    return None


def build_media_lookup(
    dataframe: pd.DataFrame,
    id_column: str,
) -> dict[str, dict[str, Any]]:
    """Build a media metadata dictionary indexed by media ID."""
    lookup: dict[str, dict[str, Any]] = {}

    for row in dataframe.to_dict(orient="records"):
        media_id = normalize_text(row.get(id_column))

        if media_id:
            lookup[media_id] = row

    return lookup


def load_existing_cache(
    cache_path: Path,
    id_column: str,
) -> dict[str, dict[str, Any]]:
    """Load a previously generated media cache."""
    if not cache_path.exists():
        return {}

    dataframe = pd.read_csv(cache_path)

    if id_column not in dataframe.columns:
        return {}

    return {
        normalize_text(row[id_column]): row
        for row in dataframe.to_dict(orient="records")
        if normalize_text(row.get(id_column))
    }


class ImageOCRProcessor:
    """Extract text from posters and screenshots using EasyOCR."""

    def __init__(self) -> None:
        self._reader = None

    def _load_model(self) -> None:
        if self._reader is not None:
            return

        try:
            import easyocr
        except ImportError as error:
            raise RuntimeError(
                "EasyOCR is not installed. Run: pip install easyocr"
            ) from error

        print("Loading EasyOCR model...")

        self._reader = easyocr.Reader(
            ["en"],
            gpu=False,
            verbose=False,
        )

    def extract(self, image_path: Path) -> dict[str, Any]:
        self._load_model()

        try:
            results = self._reader.readtext(
                str(image_path),
                detail=1,
                paragraph=False,
                decoder="greedy",
                batch_size=1,
                workers=0,
            )
        except Exception as error:
            return {
                "ocr_text": "",
                "ocr_confidence": 0.0,
                "ocr_error": str(error),
            }

        recognized_items: list[tuple[list, str, float]] = []

        for result in results:
            if not isinstance(result, (list, tuple)):
                continue

            if len(result) < 3:
                continue

            bounding_box, text, confidence = result

            normalized_text = normalize_text(text)

            try:
                numeric_confidence = float(confidence)
            except (TypeError, ValueError):
                continue

            if (
                normalized_text
                and numeric_confidence >= 0.30
            ):
                recognized_items.append(
                    (
                        bounding_box,
                        normalized_text,
                        numeric_confidence,
                    )
                )

        # Sort approximately from top to bottom, then left to right.
        recognized_items.sort(
            key=lambda item: (
                min(point[1] for point in item[0]),
                min(point[0] for point in item[0]),
            )
        )

        texts = [
            item[1]
            for item in recognized_items
        ]

        confidence_scores = [
            item[2]
            for item in recognized_items
        ]

        average_confidence = (
            sum(confidence_scores) / len(confidence_scores)
            if confidence_scores
            else 0.0
        )

        return {
            "ocr_text": " ".join(texts),
            "ocr_confidence": max(
                0.0,
                min(1.0, average_confidence),
            ),
            "ocr_error": "",
        }


class VoiceTranscriber:
    """Transcribe voice notes using Faster-Whisper."""

    def __init__(self) -> None:
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return

        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError(
                "Faster-Whisper is not installed. Run: "
                "pip install faster-whisper"
            ) from error

        print(
            f"Loading Faster-Whisper model "
            f"'{WHISPER_MODEL_SIZE}'..."
        )

        self._model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
        )

    def transcribe(self, audio_path: Path) -> dict[str, Any]:
        self._load_model()

        try:
            segments, info = self._model.transcribe(
                str(audio_path),
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=True,
            )

            transcript_parts: list[str] = []
            segment_probabilities: list[float] = []

            for segment in segments:
                text = normalize_text(segment.text)

                if text:
                    transcript_parts.append(text)

                no_speech_probability = float(
                    getattr(
                        segment,
                        "no_speech_prob",
                        0.0,
                    )
                )

                segment_probabilities.append(
                    1.0 - no_speech_probability
                )

            transcript = " ".join(transcript_parts)

            segment_confidence = (
                sum(segment_probabilities)
                / len(segment_probabilities)
                if segment_probabilities
                else 0.0
            )

            language_confidence = float(
                getattr(
                    info,
                    "language_probability",
                    0.0,
                )
            )

            overall_confidence = (
                0.65 * segment_confidence
                + 0.35 * language_confidence
            )

            return {
                "voice_transcript": transcript,
                "voice_language": str(
                    getattr(info, "language", "unknown")
                ),
                "voice_confidence": max(
                    0.0,
                    min(1.0, overall_confidence),
                ),
                "voice_error": "",
            }

        except Exception as error:
            return {
                "voice_transcript": "",
                "voice_language": "unknown",
                "voice_confidence": 0.0,
                "voice_error": str(error),
            }


def process_images(
    dataset: Dataset,
    force: bool = False,
) -> pd.DataFrame:
    """Run OCR over all images and cache the results."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    existing_cache = (
        {}
        if force
        else load_existing_cache(
            IMAGE_CACHE_PATH,
            "image_id",
        )
    )

    processor = ImageOCRProcessor()
    output_rows: list[dict[str, Any]] = []

    total_images = len(dataset.images)

    for index, row in enumerate(
        dataset.images.to_dict(orient="records"),
        start=1,
    ):
        image_id = normalize_text(row.get("image_id"))

        if image_id in existing_cache:
            output_rows.append(existing_cache[image_id])
            continue

        image_path = resolve_media_path(row.get("file_path"))

        print(
            f"OCR image {index}/{total_images}: "
            f"{image_id}"
        )

        if image_path is None:
            result = {
                "ocr_text": "",
                "ocr_confidence": 0.0,
                "ocr_error": "Media file not found",
            }
        else:
            result = processor.extract(image_path)

        output_rows.append(
            {
                "image_id": image_id,
                "file_path": (
                    str(image_path)
                    if image_path is not None
                    else ""
                ),
                **result,
            }
        )

    output = pd.DataFrame(output_rows)

    output.to_csv(
        IMAGE_CACHE_PATH,
        index=False,
    )

    return output


def process_voice_notes(
    dataset: Dataset,
    force: bool = False,
) -> pd.DataFrame:
    """Transcribe all voice notes and cache the results."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    existing_cache = (
        {}
        if force
        else load_existing_cache(
            VOICE_CACHE_PATH,
            "voice_note_id",
        )
    )

    processor = VoiceTranscriber()
    output_rows: list[dict[str, Any]] = []

    total_voice_notes = len(dataset.voice_notes)

    for index, row in enumerate(
        dataset.voice_notes.to_dict(orient="records"),
        start=1,
    ):
        voice_note_id = normalize_text(
            row.get("voice_note_id")
        )

        if voice_note_id in existing_cache:
            output_rows.append(
                existing_cache[voice_note_id]
            )
            continue

        audio_path = resolve_media_path(
            row.get("file_path")
        )

        print(
            f"Transcribing voice note "
            f"{index}/{total_voice_notes}: "
            f"{voice_note_id}"
        )

        if audio_path is None:
            result = {
                "voice_transcript": "",
                "voice_language": "unknown",
                "voice_confidence": 0.0,
                "voice_error": "Media file not found",
            }
        else:
            result = processor.transcribe(audio_path)

        output_rows.append(
            {
                "voice_note_id": voice_note_id,
                "file_path": (
                    str(audio_path)
                    if audio_path is not None
                    else ""
                ),
                **result,
            }
        )

    output = pd.DataFrame(output_rows)

    output.to_csv(
        VOICE_CACHE_PATH,
        index=False,
    )

    return output


def create_text_lookup(
    dataframe: pd.DataFrame,
    id_column: str,
    text_column: str,
) -> dict[str, str]:
    """Create a media-ID to extracted-text dictionary."""
    lookup: dict[str, str] = {}

    for row in dataframe.to_dict(orient="records"):
        media_id = normalize_text(row.get(id_column))
        extracted_text = normalize_text(
            row.get(text_column)
        )

        if media_id:
            lookup[media_id] = extracted_text

    return lookup


def create_quality_lookup(
    dataframe: pd.DataFrame,
    id_column: str,
    quality_column: str,
) -> dict[str, float]:
    """Create a media-ID to confidence dictionary."""
    lookup: dict[str, float] = {}

    for row in dataframe.to_dict(orient="records"):
        media_id = normalize_text(row.get(id_column))

        try:
            confidence = float(
                row.get(quality_column, 0.0)
            )
        except (TypeError, ValueError):
            confidence = 0.0

        if media_id:
            lookup[media_id] = max(
                0.0,
                min(1.0, confidence),
            )

    return lookup


def combine_message_content(
    original_text: str,
    ocr_text: str = "",
    voice_transcript: str = "",
) -> str:
    """Combine all available message modalities."""
    content_parts = [
        normalize_text(original_text),
        normalize_text(ocr_text),
        normalize_text(voice_transcript),
    ]

    return " ".join(
        part for part in content_parts if part
    )


def build_processed_content(
    messages: pd.DataFrame,
    image_ocr: pd.DataFrame,
    voice_transcripts: pd.DataFrame,
) -> pd.DataFrame:
    """Build a unified multimodal representation."""
    image_text_lookup = create_text_lookup(
        image_ocr,
        "image_id",
        "ocr_text",
    )

    image_quality_lookup = create_quality_lookup(
        image_ocr,
        "image_id",
        "ocr_confidence",
    )

    voice_text_lookup = create_text_lookup(
        voice_transcripts,
        "voice_note_id",
        "voice_transcript",
    )

    voice_quality_lookup = create_quality_lookup(
        voice_transcripts,
        "voice_note_id",
        "voice_confidence",
    )

    output_rows: list[dict[str, Any]] = []

    for message in messages.to_dict(orient="records"):
        message_id = normalize_text(
            message.get("message_id")
        )

        media_type = normalize_text(
            message.get("media_type")
        ).lower()

        media_id = normalize_text(
            message.get("media_id")
        )

        original_text = normalize_text(
            message.get("message_text")
        )

        ocr_text = ""
        voice_transcript = ""
        media_quality = 1.0 if original_text else 0.0

        if media_type == "image":
            ocr_text = image_text_lookup.get(
                media_id,
                "",
            )

            media_quality = image_quality_lookup.get(
                media_id,
                0.0,
            )

        elif media_type == "voice":
            voice_transcript = voice_text_lookup.get(
                media_id,
                "",
            )

            media_quality = voice_quality_lookup.get(
                media_id,
                0.0,
            )

        combined_text = combine_message_content(
            original_text=original_text,
            ocr_text=ocr_text,
            voice_transcript=voice_transcript,
        )

        output_rows.append(
            {
                "message_id": message_id,
                "original_text": original_text,
                "ocr_text": ocr_text,
                "voice_transcript": voice_transcript,
                "combined_text": combined_text,
                "media_type": media_type or "text",
                "media_id": media_id,
                "media_quality": media_quality,
                "content_available": int(
                    bool(combined_text)
                ),
            }
        )

    return pd.DataFrame(output_rows)


def process_all_media(
    dataset: Dataset,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process images and voice notes."""
    image_ocr = process_images(
        dataset,
        force=force,
    )

    voice_transcripts = process_voice_notes(
        dataset,
        force=force,
    )

    return image_ocr, voice_transcripts


def save_multimodal_content_tables(
    dataset: Dataset,
    force_media_processing: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process media and build incoming/history content tables."""
    image_ocr, voice_transcripts = process_all_media(
        dataset,
        force=force_media_processing,
    )

    incoming_content = build_processed_content(
        dataset.messages,
        image_ocr,
        voice_transcripts,
    )

    historical_content = build_processed_content(
        dataset.message_history,
        image_ocr,
        voice_transcripts,
    )

    incoming_content.to_csv(
        CACHE_DIR / "incoming_content.csv",
        index=False,
    )

    historical_content.to_csv(
        CACHE_DIR / "history_content.csv",
        index=False,
    )

    return incoming_content, historical_content


# Backward-compatible name used by main.py.
def save_initial_content_tables(
    dataset: Dataset,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return save_multimodal_content_tables(
        dataset,
        force_media_processing=False,
    )