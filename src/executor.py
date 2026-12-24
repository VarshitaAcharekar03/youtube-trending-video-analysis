from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.io as pio

from src.config import ALLOWED_METRICS, CLEAN_CSV, DATA_CAVEATS, PRIMARY_CSV


def load_clean_df() -> pd.DataFrame:
    path = CLEAN_CSV if CLEAN_CSV.exists() else PRIMARY_CSV
    df = pd.read_csv(path)
    for col in ("publish_date", "trending_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def _apply_filters(df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    if not filters:
        return out
    if filters.get("trending_country") and "trending_country" in out.columns:
        out = out[out["trending_country"].isin(filters["trending_country"])]
    if filters.get("category") and "category" in out.columns:
        mask = out["category"].astype(str).str.contains(str(filters["category"]), case=False, na=False)
        out = out[mask]
    if filters.get("year") is not None and "year" in out.columns:
        out = out[out["year"] == int(filters["year"])]
    if filters.get("channel_verified") is not None and "channel_verified" in out.columns:
        out = out[out["channel_verified"] == int(bool(filters["channel_verified"]))]
    return out


def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    safe = df.replace([float("inf"), float("-inf")], None)
    records = safe.where(pd.notna(safe), None).to_dict(orient="records")
    for row in records:
        for key, value in list(row.items()):
            if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                row[key] = None
    return records


def _empty_response(prompt: str, plan: dict[str, Any], message: str) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "plan": plan,
        "row_count": 0,
        "table": [],
        "chart": None,
        "insights": [message],
        "caveats": DATA_CAVEATS,
    }


def execute_query(prompt: str, plan: dict[str, Any], df: pd.DataFrame | None = None) -> dict[str, Any]:
    data = load_clean_df() if df is None else df
    filtered = _apply_filters(data, plan.get("filters", {}))

    if filtered.empty:
        return _empty_response(
            prompt,
            plan,
            "No rows matched the active filters. Try widening the country, category, or year filter.",
        )

    metric_key = plan.get("metric", "engagement_score")
    source_col, agg_func = ALLOWED_METRICS.get(metric_key, ("engagement_score", "mean"))
    group_by = plan.get("group_by") if plan.get("group_by") in filtered.columns else "category"
    top_n = int(plan.get("top_n", 10))
    sort_desc = bool(plan.get("sort_desc", True))
    chart_type = plan.get("chart_type", "bar")

    fig = None
    insights: list[str] = []

    if chart_type == "scatter" and {"views", "engagement_score"}.issubset(filtered.columns):
        sample = filtered.dropna(subset=["views", "engagement_score"]).head(1500)
        if sample.empty:
            return _empty_response(prompt, plan, "No non-null rows available for scatter plot.")
        color_col = "trending_country" if "trending_country" in sample.columns else None
        hover_cols = [c for c in ("title", "category") if c in sample.columns]
        fig = px.scatter(
            sample,
            x="views",
            y="engagement_score",
            color=color_col,
            hover_data=hover_cols or None,
            title=f"Views vs. Engagement Score (n={len(sample):,} sampled)",
        )
        table_cols = [
            c for c in ("video_id", "trending_country", "category", "views", "engagement_score")
            if c in sample.columns
        ]
        table_df = sample[table_cols].head(15)
        cat_count = filtered["category"].nunique() if "category" in filtered.columns else 0
        insights = [
            f"Filtered sample contains {len(filtered):,} trending rows across {cat_count} categories.",
            f"Median views: {filtered['views'].median():,.0f}; median engagement score: {filtered['engagement_score'].median():.2f}.",
        ]
    elif chart_type == "box" and source_col in filtered.columns:
        valid = filtered.dropna(subset=[group_by, source_col])
        top_groups = valid[group_by].value_counts().head(min(top_n, 8)).index
        box_df = valid[valid[group_by].isin(top_groups)]
        if box_df.empty:
            return _empty_response(prompt, plan, f"No valid rows for box plot grouped by {group_by}.")
        fig = px.box(
            box_df,
            x=group_by,
            y=source_col,
            title=f"{metric_key} distribution by {group_by}",
        )
        table_df = (
            box_df.groupby(group_by, observed=False)[source_col]
            .agg(["count", "median", "mean"])
            .reset_index()
            .sort_values("median", ascending=not sort_desc)
            .head(top_n)
        )
        leader = table_df.iloc[0]
        insights = [
            f"Box plot covers {len(top_groups)} groups (n={len(box_df):,}).",
            f"Highest median {metric_key}: {leader[group_by]} ({leader['median']:.2f}).",
        ]
    else:
        if source_col not in filtered.columns:
            return _empty_response(prompt, plan, f"Metric column '{source_col}' is not present in the dataset.")
        grouped = (
            filtered.groupby(group_by, observed=False)[source_col]
            .agg(value=agg_func, sample_rows="count")
            .reset_index()
            .dropna(subset=["value"])
        )
        if grouped.empty:
            return _empty_response(prompt, plan, f"No aggregated values available for {metric_key} by {group_by}.")

        if chart_type == "line":
            grouped = grouped.sort_values(group_by, ascending=True)
            fig = px.line(grouped, x=group_by, y="value", markers=True, title=f"{metric_key} by {group_by}")
        else:
            grouped = grouped.sort_values("value", ascending=not sort_desc).head(top_n)
            fig = px.bar(
                grouped,
                x=group_by,
                y="value",
                hover_data=["sample_rows"],
                title=f"Top {group_by} by {metric_key}",
            )

        table_df = grouped.rename(columns={"value": metric_key})
        leader = grouped.iloc[0]
        insights = [
            f"Analyzed {len(filtered):,} rows; top {group_by} for {metric_key} is {leader[group_by]} ({leader['value']:.2f}).",
            f"Planner mode: {plan.get('planner', 'unknown')}. Check sample_rows before drawing conclusions.",
        ]

    if plan.get("note"):
        insights.insert(0, plan["note"])

    chart_payload = json.loads(pio.to_json(fig)) if fig is not None else None

    return {
        "prompt": prompt,
        "plan": plan,
        "row_count": int(len(filtered)),
        "table": _clean_records(table_df.round(3)),
        "chart": chart_payload,
        "insights": insights,
        "caveats": DATA_CAVEATS,
    }
