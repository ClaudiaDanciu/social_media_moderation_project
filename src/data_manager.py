"""Data loading, cleaning, backup/restore and audit logging."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from config import AUDIT_LOG_FILE, BACKUP_FILE, CSV_FILES, MODERATION_ORDER, PROCESSED_DIR, RAW_DIR


def parse_datetime_series(series: pd.Series) -> pd.Series:
    """Parse mixed timestamp formats robustly.

    The supplied dataset contains ISO-style dates and slash-separated dates. This helper
    first tries pandas' mixed parser and then retries unparsed values with day-first parsing.
    """
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    missing = parsed.isna() & series.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(series.loc[missing], errors="coerce", dayfirst=True)
    return parsed


class AuditLogger:
    """CSV audit logger for transformations and analysis decisions."""

    def __init__(self, log_file: Path = AUDIT_LOG_FILE):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_file.exists():
            pd.DataFrame(columns=["timestamp", "action", "details"]).to_csv(self.log_file, index=False)

    def log(self, action: str, details: str) -> None:
        row = pd.DataFrame(
            [{"timestamp": datetime.now().isoformat(timespec="seconds"), "action": action, "details": details}]
        )
        row.to_csv(self.log_file, mode="a", header=False, index=False)


class SocialMediaDataManager:
    """Owns the raw, cleaned, translated and merged datasets."""

    def __init__(self, raw_dir: Path = RAW_DIR, backup_file: Path = BACKUP_FILE):
        self.raw_dir = Path(raw_dir)
        self.backup_file = Path(backup_file)
        self.audit = AuditLogger()
        self.raw: Dict[str, pd.DataFrame] = {}
        self.cleaned: Dict[str, pd.DataFrame] = {}
        self.human_posts: Optional[pd.DataFrame] = None
        self.human_interactions: Optional[pd.DataFrame] = None
        self.post_metrics: Optional[pd.DataFrame] = None

    def load_csvs(self) -> Dict[str, pd.DataFrame]:
        """Load all required CSV files from the raw data directory."""
        loaded: Dict[str, pd.DataFrame] = {}
        missing = []
        for key, filename in CSV_FILES.items():
            path = self.raw_dir / filename
            if not path.exists():
                missing.append(str(path))
                continue
            loaded[key] = pd.read_csv(path, encoding="latin1")
        if missing:
            raise FileNotFoundError("Missing required CSV files: " + ", ".join(missing))
        self.raw = loaded
        self.audit.log("load_csvs", f"Loaded {', '.join(CSV_FILES.values())} from {self.raw_dir}")
        return self.raw

    def clean_and_prepare(self) -> Dict[str, pd.DataFrame]:
        """Clean source tables and create analysis-ready merged data.

        Human behaviour analysis excludes bot-created posts and bot user interactions.
        """
        if not self.raw:
            self.load_csvs()

        users = self.raw["users"].copy()
        posts = self.raw["posts"].copy()
        interactions = self.raw["interactions"].copy()
        topics = self.raw["topics"].copy()

        # USERS
        users["user_id"] = users["user_id"].astype(str).str.strip()
        users["username"] = users["username"].astype(str).str.strip()
        users["account_type"] = users["account_type"].astype(str).str.lower().str.strip()
        users["location"] = users["location"].fillna("Unknown").astype(str).str.strip()
        users["join_date"] = parse_datetime_series(users["join_date"])
        users["verified"] = users["verified"].astype(bool)
        users["followers_count"] = pd.to_numeric(users["followers_count"], errors="coerce").fillna(0).astype(int)

        # POSTS
        if "text_preview" in posts.columns:
            posts = posts.rename(columns={"text_preview": "content_preview"})
        posts["post_id"] = posts["post_id"].astype(str).str.strip()
        posts["user_id"] = posts["user_id"].astype(str).str.strip()
        posts["timestamp"] = parse_datetime_series(posts["timestamp"])
        posts["content_type"] = posts["content_type"].astype(str).str.lower().str.strip()
        posts["content_preview"] = posts["content_preview"].fillna("[missing preview]").astype(str)
        posts["topic_id"] = posts["topic_id"].fillna("UNKNOWN").astype(str).str.strip()
        posts["language"] = posts["language"].fillna("unknown").astype(str).str.lower().str.strip()
        posts["hour"] = posts["timestamp"].dt.hour
        posts["date"] = posts["timestamp"].dt.date.astype(str)

        # INTERACTIONS
        interactions["interaction_id"] = interactions["interaction_id"].astype(str).str.strip()
        interactions["post_id"] = interactions["post_id"].astype(str).str.strip()
        interactions["user_id"] = interactions["user_id"].astype(str).str.strip()
        interactions["interaction_type"] = interactions["interaction_type"].astype(str).str.lower().str.strip()
        interactions["timestamp"] = parse_datetime_series(interactions["timestamp"])
        interactions["reaction_type"] = interactions["reaction_type"].fillna("none").astype(str).str.lower().str.strip()
        interactions["hour"] = interactions["timestamp"].dt.hour

        # TOPICS
        topics["topic_id"] = topics["topic_id"].astype(str).str.strip()
        topics["topic_name"] = topics["topic_name"].astype(str).str.lower().str.strip()
        topics["category"] = topics["category"].astype(str).str.lower().str.strip()
        topics["moderation_level"] = topics["moderation_level"].astype(str).str.lower().str.strip()
        topics["moderation_score"] = topics["moderation_level"].map(MODERATION_ORDER)

        self.cleaned = {"users": users, "posts": posts, "interactions": interactions, "topics": topics}
        self._build_human_analysis_tables()
        self.audit.log(
            "clean_and_prepare",
            "Renamed text_preview, parsed dates, filled missing values, encoded moderation level, excluded bot data for human analysis.",
        )
        return self.cleaned

    def _build_human_analysis_tables(self) -> None:
        users = self.cleaned["users"]
        posts = self.cleaned["posts"]
        interactions = self.cleaned["interactions"]
        topics = self.cleaned["topics"]

        post_author = users[["user_id", "account_type", "verified", "followers_count"]].rename(
            columns={
                "account_type": "author_account_type",
                "verified": "author_verified",
                "followers_count": "author_followers_count",
            }
        )

        posts_with_authors = posts.merge(post_author, on="user_id", how="left")
        posts_with_authors["author_account_type"] = posts_with_authors["author_account_type"].fillna("unknown")
        human_posts = posts_with_authors[posts_with_authors["author_account_type"] != "bot"].copy()
        human_posts = human_posts.merge(topics, on="topic_id", how="left")
        human_posts[["topic_name", "category", "moderation_level"]] = human_posts[
            ["topic_name", "category", "moderation_level"]
        ].fillna("unknown")
        human_posts["moderation_score"] = human_posts["moderation_level"].map(MODERATION_ORDER)

        interaction_user = users[["user_id", "account_type"]].rename(
            columns={"user_id": "interaction_user_id", "account_type": "interaction_account_type"}
        )
        interactions_renamed = interactions.rename(columns={"user_id": "interaction_user_id"})
        human_interactions = interactions_renamed.merge(interaction_user, on="interaction_user_id", how="left")
        human_interactions["interaction_account_type"] = human_interactions["interaction_account_type"].fillna("unknown")
        human_interactions = human_interactions[human_interactions["interaction_account_type"] != "bot"].copy()
        human_interactions = human_interactions.merge(
            human_posts[
                [
                    "post_id",
                    "user_id",
                    "content_type",
                    "topic_id",
                    "topic_name",
                    "category",
                    "moderation_level",
                    "moderation_score",
                    "author_account_type",
                    "author_verified",
                    "has_media",
                    "language",
                    "hour",
                ]
            ].rename(columns={"user_id": "author_user_id", "hour": "post_hour"}),
            on="post_id",
            how="inner",
        )

        metrics = (
            human_interactions.pivot_table(
                index="post_id",
                columns="interaction_type",
                values="interaction_id",
                aggfunc="count",
                fill_value=0,
            )
            .reset_index()
            .rename_axis(None, axis=1)
        )
        for col in ["like", "comment", "share", "report", "save"]:
            if col not in metrics.columns:
                metrics[col] = 0
        metrics = metrics.rename(
            columns={
                "like": "like_count",
                "comment": "comment_count",
                "share": "share_count",
                "report": "report_count",
                "save": "save_count",
            }
        )
        count_cols = ["like_count", "comment_count", "share_count", "report_count", "save_count"]
        metrics["total_interactions"] = metrics[count_cols].sum(axis=1)
        metrics["report_rate"] = metrics["report_count"] / metrics["total_interactions"].replace(0, pd.NA)
        metrics["report_rate"] = metrics["report_rate"].fillna(0)
        metrics = metrics.merge(human_posts, on="post_id", how="right")
        metrics[count_cols + ["total_interactions", "report_rate"]] = metrics[
            count_cols + ["total_interactions", "report_rate"]
        ].fillna(0)

        self.human_posts = human_posts
        self.human_interactions = human_interactions
        self.post_metrics = metrics

    def save_json_backup(self, path: Optional[Path] = None) -> Path:
        """Save cleaned state as nested JSON (non-CSV translated format)."""
        if not self.cleaned:
            self.clean_and_prepare()
        path = Path(path or self.backup_file)
        path.parent.mkdir(parents=True, exist_ok=True)

        users = self.cleaned["users"].copy()
        posts = self.cleaned["posts"].copy()
        interactions = self.cleaned["interactions"].copy()
        topics = self.cleaned["topics"].copy()

        # Convert datetimes for JSON serialisation.
        for df in [users, posts, interactions]:
            for col in df.select_dtypes(include=["datetime64[ns]"]).columns:
                df[col] = df[col].dt.strftime("%Y-%m-%dT%H:%M:%S")

        topic_lookup = topics.set_index("topic_id").to_dict(orient="index")
        interaction_groups = {pid: group.to_dict(orient="records") for pid, group in interactions.groupby("post_id")}
        post_groups = {uid: group.to_dict(orient="records") for uid, group in posts.groupby("user_id")}

        translated_users = []
        for user in users.to_dict(orient="records"):
            uid = user["user_id"]
            user_posts = []
            for post in post_groups.get(uid, []):
                post["topic"] = topic_lookup.get(post.get("topic_id"), {})
                post["interactions"] = interaction_groups.get(post["post_id"], [])
                user_posts.append(post)
            user["posts"] = user_posts
            translated_users.append(user)

        payload = {
            "metadata": {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "format": "nested_json",
                "description": "Translated social media moderation dataset preserving users, posts, topics and interactions.",
            },
            "users": translated_users,
            "topics": topics.to_dict(orient="records"),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        self.audit.log("save_json_backup", f"Saved translated nested JSON backup to {path}")
        return path

    def restore_from_json_backup(self, path: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
        """Restore cleaned tables from nested JSON backup."""
        path = Path(path or self.backup_file)
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        users_records = []
        posts_records = []
        interactions_records = []
        for user in payload["users"]:
            posts = user.pop("posts", [])
            users_records.append(user)
            for post in posts:
                post.pop("topic", None)
                interactions = post.pop("interactions", [])
                posts_records.append(post)
                interactions_records.extend(interactions)

        self.cleaned = {
            "users": pd.DataFrame(users_records),
            "posts": pd.DataFrame(posts_records),
            "interactions": pd.DataFrame(interactions_records),
            "topics": pd.DataFrame(payload["topics"]),
        }
        for key in ["users", "posts", "interactions"]:
            for col in ["join_date", "timestamp"]:
                if col in self.cleaned[key].columns:
                    self.cleaned[key][col] = parse_datetime_series(self.cleaned[key][col])
        self._build_human_analysis_tables()
        self.audit.log("restore_from_json_backup", f"Restored data from {path}")
        return self.cleaned

    def summary(self) -> str:
        if not self.cleaned:
            return "No cleaned data loaded."
        return (
            f"Users: {len(self.cleaned['users'])}\n"
            f"Posts: {len(self.cleaned['posts'])}\n"
            f"Interactions: {len(self.cleaned['interactions'])}\n"
            f"Topics: {len(self.cleaned['topics'])}\n"
            f"Human posts for analysis: {len(self.human_posts) if self.human_posts is not None else 0}\n"
            f"Human interactions for analysis: {len(self.human_interactions) if self.human_interactions is not None else 0}"
        )
