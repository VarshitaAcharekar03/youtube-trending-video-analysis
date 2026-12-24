from __future__ import annotations

import json
import pandas as pd

from src.config import (
    CLEAN_CSV,
    CLEAN_PARQUET,
    PROCESSED_DATA_DIR,
    PRIMARY_CSV,
    RAW_DATA_DIR,
)


def load_category_maps() -> dict[str, dict[str, str]]:
    maps: dict[str, dict[str, str]] = {}
    for code in ("IN", "US"):
        path = RAW_DATA_DIR / f"{code}_category_id.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            maps[code] = {
                str(item["id"]): item["snippet"]["title"]
                for item in payload.get("items", [])
            }
    return maps


def prepare_dataset(save: bool = True) -> pd.DataFrame:
    df = pd.read_csv(PRIMARY_CSV)

    # Parse dates safely
    for col in ("publish_date", "trending_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Normalize numeric columns without silently replacing NaNs with 0
    numeric_cols = [
        "views",
        "likes",
        "dislikes",
        "comments",
        "subscriber_count",
        "duration_seconds",
        "days_to_trend",
        "engagement_score",
        "like_view_ratio_pct",
        "comment_view_ratio_pct",
        "clickbait_score",
        "title_length",
        "tag_count",
        "description_length",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Clean text/category fields
    df["trending_country"] = df["trending_country"].astype(str).str.strip().str.upper()
    df["category"] = df["category"].astype(str).str.strip()

    # Flag potential engagement anomalies for EDA transparency
    df["is_high_engagement"] = df["engagement_score"] >= df["engagement_score"].quantile(0.90)
    df["duration_bucket"] = pd.cut(
        df["duration_seconds"],
        bins=[-1, 60, 300, 900, 10**9],
        labels=["shorts_<=60s", "short_1-5m", "medium_5-15m", "long_>15m"],
    )

    # Exact duplicate guard (keep first)
    df = df.drop_duplicates(subset=["video_id", "trending_country", "trending_date"], keep="first")

    if save:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEAN_CSV, index=False)
        try:
            df.to_parquet(CLEAN_PARQUET, index=False)
        except Exception:
            # Fallback if pyarrow/fastparquet isn't installed yet
            pass

    return df


if __name__ == "__main__":
    cleaned = prepare_dataset(save=True)
    print(f"Prepared {len(cleaned):,} rows x {cleaned.shape[1]} columns.")
    print("Top countries:", cleaned["trending_country"].value_counts().head(5).to_dict())
