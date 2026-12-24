from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "reports" / "figures"

PRIMARY_CSV = RAW_DATA_DIR / "trending_videos.csv"
CATEGORY_SUMMARY_CSV = RAW_DATA_DIR / "category_summary.csv"
COUNTRY_SUMMARY_CSV = RAW_DATA_DIR / "country_summary.csv"
YEARLY_TRENDS_CSV = RAW_DATA_DIR / "yearly_trends.csv"

CLEAN_PARQUET = PROCESSED_DATA_DIR / "trending_videos_clean.parquet"
CLEAN_CSV = PROCESSED_DATA_DIR / "trending_videos_clean.csv"

DEFAULT_COUNTRIES = ["IN", "US"]

ALLOWED_GROUP_BY = {
    "category",
    "trending_country",
    "channel_name",
    "year",
    "month",
    "day_of_week",
    "language",
    "channel_verified",
    "comments_enabled",
    "caption_available",
    "made_for_kids",
    "has_emoji_title",
    "has_question_title",
    "has_links_description",
}

ALLOWED_METRICS = {
    "views": ("views", "mean"),
    "total_views": ("views", "sum"),
    "median_views": ("views", "median"),
    "likes": ("likes", "mean"),
    "comments": ("comments", "mean"),
    "engagement_score": ("engagement_score", "mean"),
    "like_view_ratio_pct": ("like_view_ratio_pct", "mean"),
    "comment_view_ratio_pct": ("comment_view_ratio_pct", "mean"),
    "clickbait_score": ("clickbait_score", "mean"),
    "days_to_trend": ("days_to_trend", "mean"),
    "duration_seconds": ("duration_seconds", "median"),
    "video_count": ("video_id", "nunique"),
}

ALLOWED_CHARTS = {"bar", "line", "scatter", "box", "heatmap"}

DATA_CAVEATS = [
    "trending_videos.csv contains engineered/synthetic-style attributes (such as clickbait_score and multi-year dislikes) and should be distinguished from raw YouTube Data API exports during viva.",
    "Engagement ratios can be skewed by viral outliers; check median and sample counts alongside averages.",
]
