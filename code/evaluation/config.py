from pathlib import Path


# config.py is located at:
# project_root/code/evaluation/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
CACHE_DIR = PROJECT_ROOT / "cache"
MODELS_DIR = PROJECT_ROOT / "models"

OUTPUT_PATH = DATASET_DIR / "output.csv"


DATASET_FILES = {
    "messages": "messages.csv",
    "sample_messages": "sample_messages.csv",
    "users": "users.csv",
    "groups": "groups.csv",
    "group_members": "group_members.csv",
    "business_accounts": "business_accounts.csv",
    "user_business_history": "user_business_history.csv",
    "message_history": "message_history.csv",
    "message_events": "message_events.csv",
    "images": "images.csv",
    "voice_notes": "voice_notes.csv",
    "daily_notification_summary": "daily_notification_summary.csv",
}


ALLOWED_ACTIONS = {
    "notify",
    "digest",
    "mute",
}


ALLOWED_MESSAGE_TYPES = {
    "personal", 
    "urgent",
    "event",
    "payment",
    "business_update",
    "promotion",
    "greeting",
    "forward",
    "spam",
    "scam",
    "unknown",
}


TEXT_EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

EMBEDDING_BATCH_SIZE = 8
SIMILARITY_EVIDENCE_THRESHOLD = 0.55
MAX_EVIDENCE_MESSAGES = 3

WHISPER_MODEL_SIZE = "small"

RANDOM_STATE = 42

HIGH_RISK_THRESHOLD = 0.80
HIGH_URGENCY_THRESHOLD = 0.70
HIGH_RELATIONSHIP_THRESHOLD = 0.75
DIRECT_MENTION_URGENCY_THRESHOLD = 0.60



def create_project_directories() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)