"""Analysis and visualisation functions for the moderation prototype."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import MODERATION_ORDER, OUTPUT_DIR

sns.set_theme(style="whitegrid")

ENGAGEMENT_METRICS = [
    "like_count",
    "comment_count",
    "share_count",
    "report_count",
    "save_count",
    "total_interactions",
    "report_rate",
]


def engagement_statistics(post_metrics: pd.DataFrame, metric: str) -> Dict[str, float | str]:
    """Return mean, median and mode for a selected engagement metric."""
    if metric not in ENGAGEMENT_METRICS:
        raise ValueError(f"Unknown metric: {metric}")
    values = pd.to_numeric(post_metrics[metric], errors="coerce").dropna()
    mode = values.mode()
    return {
        "metric": metric,
        "count": int(values.count()),
        "mean": round(float(values.mean()), 4) if not values.empty else np.nan,
        "median": round(float(values.median()), 4) if not values.empty else np.nan,
        "mode": round(float(mode.iloc[0]), 4) if not mode.empty else "No mode",
    }


def report_patterns_by_topic(post_metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate report counts and rates by topic category and moderation level."""
    result = (
        post_metrics.groupby(["category", "moderation_level"], dropna=False)
        .agg(
            posts=("post_id", "count"),
            total_interactions=("total_interactions", "sum"),
            reports=("report_count", "sum"),
            mean_report_rate=("report_rate", "mean"),
        )
        .reset_index()
    )
    result["reports_per_post"] = result["reports"] / result["posts"].replace(0, pd.NA)
    return result.sort_values(["moderation_level", "category"])


def posting_activity_pivot(human_posts: pd.DataFrame) -> pd.DataFrame:
    """Pivot activity by hour of day and topic."""
    pivot = human_posts.pivot_table(
        index="hour",
        columns="topic_name",
        values="post_id",
        aggfunc="count",
        fill_value=0,
    )
    return pivot.sort_index()


def three_variable_categorical_analysis(human_interactions: pd.DataFrame) -> pd.DataFrame:
    """Analyse category x moderation_level x interaction_type counts."""
    table = human_interactions.pivot_table(
        index="category",
        columns=["moderation_level", "interaction_type"],
        values="interaction_id",
        aggfunc="count",
        fill_value=0,
    )
    return table


def moderation_report_correlation(post_metrics: pd.DataFrame) -> Tuple[pd.DataFrame, float, float]:
    """Calculate relationship between moderation level and report frequency."""
    df = post_metrics.copy()
    df["moderation_score"] = df["moderation_level"].map(MODERATION_ORDER)
    topic_level = (
        df.groupby(["topic_id", "topic_name", "category", "moderation_level", "moderation_score"])
        .agg(
            posts=("post_id", "count"),
            reports=("report_count", "sum"),
            interactions=("total_interactions", "sum"),
        )
        .reset_index()
    )
    topic_level["reports_per_post"] = topic_level["reports"] / topic_level["posts"].replace(0, pd.NA)
    topic_level["report_rate"] = topic_level["reports"] / topic_level["interactions"].replace(0, pd.NA)
    topic_level = topic_level.fillna({"reports_per_post": 0, "report_rate": 0})
    corr_count = topic_level["moderation_score"].corr(topic_level["reports_per_post"])
    corr_rate = topic_level["moderation_score"].corr(topic_level["report_rate"])
    return topic_level, float(corr_count), float(corr_rate)


def plot_report_correlation(post_metrics: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Create correlation visualisation between moderation level and report frequency."""
    topic_level, corr_count, corr_rate = moderation_report_correlation(post_metrics)
    output_path = Path(output_path or OUTPUT_DIR / "moderation_report_correlation.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 6))
    ax = sns.regplot(
        data=topic_level,
        x="moderation_score",
        y="reports_per_post",
        scatter=True,
        ci=None,
    )
    for _, row in topic_level.iterrows():
        ax.annotate(str(row["topic_name"]), (row["moderation_score"], row["reports_per_post"]), xytext=(5, 5), textcoords="offset points")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["Low", "Medium", "High"])
    ax.set_title(f"Moderation level vs reports per post (r={corr_count:.2f}; rate r={corr_rate:.2f})")
    ax.set_xlabel("Moderation level")
    ax.set_ylabel("Reports per post")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return output_path


def plot_posting_activity_heatmap(human_posts: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Create a heatmap of posting activity by hour and topic."""
    pivot = posting_activity_pivot(human_posts)
    output_path = Path(output_path or OUTPUT_DIR / "posting_activity_by_hour_topic.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 7))
    sns.heatmap(pivot, cmap="viridis", linewidths=0.2)
    plt.title("Posting activity by hour of day and topic")
    plt.xlabel("Topic")
    plt.ylabel("Hour of day")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return output_path


def plot_categorical_analysis(human_interactions: pd.DataFrame, output_path: Path | None = None) -> Path:
    """Create grouped bar chart for category x moderation level x interaction type."""
    summary = (
        human_interactions.groupby(["category", "moderation_level", "interaction_type"])
        .size()
        .reset_index(name="count")
    )
    output_path = Path(output_path or OUTPUT_DIR / "categorical_analysis.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    g = sns.catplot(
        data=summary,
        x="interaction_type",
        y="count",
        hue="moderation_level",
        col="category",
        kind="bar",
        col_wrap=2,
        height=4,
        aspect=1.2,
        sharey=False,
    )
    g.set_titles("Category: {col_name}")
    g.set_axis_labels("Interaction type", "Count")
    g.fig.suptitle("Categorical analysis: category, moderation level and interaction type", y=1.03)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def plot_engagement_metric_distribution(post_metrics: pd.DataFrame, metric: str, output_path: Path | None = None) -> Path:
    """Create histogram for selected engagement metric."""
    if metric not in ENGAGEMENT_METRICS:
        raise ValueError(f"Unknown metric: {metric}")
    output_path = Path(output_path or OUTPUT_DIR / f"{metric}_distribution.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    values = pd.to_numeric(post_metrics[metric], errors="coerce").dropna()
    plt.hist(values, bins=25)
    plt.title(f"Distribution of {metric.replace('_', ' ')}")
    plt.xlabel(metric.replace("_", " ").title())
    plt.ylabel("Post count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
    return output_path
