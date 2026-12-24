from __future__ import annotations

import json
import os
import re
from typing import Any

from src.config import ALLOWED_CHARTS, ALLOWED_GROUP_BY, ALLOWED_METRICS, DEFAULT_COUNTRIES

DEFAULT_PLAN: dict[str, Any] = {
    "metric": "engagement_score",
    "group_by": "category",
    "agg": "mean",
    "chart_type": "bar",
    "top_n": 10,
    "filters": {"trending_country": DEFAULT_COUNTRIES},
    "sort_desc": True,
    "question_type": "aggregation",
    "note": "",
}


def _sanitize_plan(raw: dict[str, Any], original_prompt: str) -> dict[str, Any]:
    plan = dict(DEFAULT_PLAN)

    metric = str(raw.get("metric", plan["metric"])).strip()
    if metric in ALLOWED_METRICS:
        plan["metric"] = metric

    group_by = raw.get("group_by", plan["group_by"])
    if group_by in ALLOWED_GROUP_BY:
        plan["group_by"] = group_by
    elif group_by is None:
        plan["group_by"] = "category"

    chart_type = str(raw.get("chart_type", plan["chart_type"])).strip()
    if chart_type in ALLOWED_CHARTS:
        plan["chart_type"] = chart_type

    try:
        top_n = int(raw.get("top_n", 10))
        plan["top_n"] = max(1, min(top_n, 25))
    except (TypeError, ValueError):
        plan["top_n"] = 10

    plan["sort_desc"] = bool(raw.get("sort_desc", True))
    plan["question_type"] = str(raw.get("question_type", "aggregation"))
    plan["note"] = str(raw.get("note", "")).strip()

    filters = raw.get("filters")
    clean_filters: dict[str, Any] = {}
    if isinstance(filters, dict):
        if "trending_country" in filters and filters["trending_country"]:
            countries = filters["trending_country"]
            if isinstance(countries, str):
                countries = [c.strip().upper() for c in re.split(r"[,\s/]+", countries) if c.strip()]
            elif isinstance(countries, list):
                countries = [str(c).strip().upper() for c in countries if str(c).strip()]
            if countries:
                clean_filters["trending_country"] = countries
        if "category" in filters and filters["category"]:
            clean_filters["category"] = str(filters["category"]).strip()
        if "year" in filters and filters["year"] is not None:
            try:
                clean_filters["year"] = int(filters["year"])
            except (TypeError, ValueError):
                pass
        if "channel_verified" in filters and filters["channel_verified"] in (0, 1, True, False):
            clean_filters["channel_verified"] = int(bool(filters["channel_verified"]))

    unsupported = re.findall(
        r"\b(watch ?time|retention|ctr|click[- ]through|sentiment|comments text|subscribers?)\b",
        original_prompt.lower(),
    )
    if unsupported:
        plan["question_type"] = "unsupported"
        missing = ", ".join(sorted(set(unsupported)))
        prefix = f"{plan['note']} " if plan["note"] else ""
        plan["note"] = (
            f"{prefix}Requested signal ({missing}) is not directly available in the dataset; "
            "showing the closest supported metric instead."
        ).strip()

    plan["filters"] = clean_filters
    return plan


def _detect_countries(prompt_lower: str) -> list[str] | None:
    if any(k in prompt_lower for k in ("all countries", "global", "worldwide", "every country")):
        return None
    has_in = bool(re.search(r"\b(india|in)\b", prompt_lower))
    has_us = bool(re.search(r"\b(us|usa|united states|america)\b", prompt_lower))
    if has_in and has_us:
        return ["IN", "US"]
    if has_in:
        return ["IN"]
    if has_us:
        return ["US"]
    return list(DEFAULT_COUNTRIES)


def _fallback_plan(prompt: str) -> dict[str, Any]:
    p = prompt.lower()
    plan = dict(DEFAULT_PLAN)
    filters: dict[str, Any] = {}

    countries = _detect_countries(p)
    if countries:
        filters["trending_country"] = countries

    year_match = re.search(r"\b(2020|2021|2022|2023|2024|2025|2026)\b", p)
    if year_match:
        filters["year"] = int(year_match.group(1))

    if "like" in p and "view" not in p:
        plan["metric"] = "likes"
    elif "comment" in p:
        plan["metric"] = "comments"
    elif "clickbait" in p:
        plan["metric"] = "clickbait_score"
    elif "days to trend" in p or "how fast" in p:
        plan["metric"] = "days_to_trend"
    elif "count" in p or "how many" in p or "volume" in p:
        plan["metric"] = "video_count"
    elif "total views" in p:
        plan["metric"] = "total_views"
    elif "median views" in p:
        plan["metric"] = "median_views"
    elif "view" in p:
        plan["metric"] = "views"
    else:
        plan["metric"] = "engagement_score"

    if "channel" in p:
        plan["group_by"] = "channel_name"
    elif "country" in p or "region" in p or ("in" in (countries or []) and "us" in (countries or [])):
        plan["group_by"] = "trending_country"
    elif "day" in p or "weekday" in p:
        plan["group_by"] = "day_of_week"
    elif "year" in p or "over time" in p or "yearly" in p:
        plan["group_by"] = "year"
        plan["chart_type"] = "line"
        plan["sort_desc"] = False
    elif "verified" in p:
        plan["group_by"] = "channel_verified"
    else:
        plan["group_by"] = "category"

    if "scatter" in p or "vs" in p or "correlation" in p:
        plan["chart_type"] = "scatter"
    elif "box" in p or "distribution" in p or "spread" in p:
        plan["chart_type"] = "box"

    plan["filters"] = filters
    return _sanitize_plan(plan, prompt)


def plan_query(prompt: str) -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        plan = _fallback_plan(prompt)
        plan["planner"] = "deterministic_fallback"
        return plan

    try:
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        system_instruction = (
            "Return ONLY valid JSON with keys: metric, group_by, chart_type, top_n, sort_desc, "
            "question_type, filters, note. "
            f"Allowed metrics: {sorted(ALLOWED_METRICS.keys())}. "
            f"Allowed group_by: {sorted(ALLOWED_GROUP_BY)}. "
            f"Allowed chart_type: {sorted(ALLOWED_CHARTS)}. "
            "Allowed filter keys: trending_country (list of ISO codes), category, year, channel_verified (0/1)."
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"{system_instruction}\n\nUser prompt: {prompt}",
        )
        text = (response.text or "").strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE)
        parsed = json.loads(text)
        plan = _sanitize_plan(parsed, prompt)
        plan["planner"] = "gemini_json"
        return plan
    except Exception as exc:
        plan = _fallback_plan(prompt)
        plan["planner"] = "deterministic_fallback"
        note = f"Fallback used ({exc.__class__.__name__})."
        plan["note"] = f"{note} {plan.get('note', '')}".strip()
        return plan
