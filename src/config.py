from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = PROJECT_ROOT / "logs"

BACKUP_FILE = PROCESSED_DIR / "social_media_backup.json"
AUDIT_LOG_FILE = LOG_DIR / "audit_log.csv"

CSV_FILES = {
    "users": "USERS.csv",
    "posts": "POSTS.csv",
    "interactions": "INTERACTIONS.csv",
    "topics": "TOPICS.csv",
}

MODERATION_ORDER = {"low": 1, "medium": 2, "high": 3}
