from __future__ import annotations

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.config import (
    ALLOWED_CHARTS,
    ALLOWED_GROUP_BY,
    ALLOWED_METRICS,
    BASE_DIR,
    DEFAULT_COUNTRIES,
    DATA_CAVEATS,
)
from src.executor import execute_query, load_clean_df
from src.query_planner import plan_query

app = FastAPI(title="YouTube Trending Conversational EDA API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_DF_CACHE = None


def get_df():
    global _DF_CACHE
    if _DF_CACHE is None:
        _DF_CACHE = load_clean_df()
    return _DF_CACHE


class AskRequest(BaseModel):
    prompt: str


@app.get("/health")
def health():
    df = get_df()
    return {
        "status": "ok",
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
    }


@app.get("/schema")
def schema():
    df = get_df()
    return {
        "default_countries": DEFAULT_COUNTRIES,
        "countries": sorted(df["trending_country"].dropna().unique().tolist()),
        "categories": sorted(df["category"].dropna().unique().tolist()),
        "years": sorted(int(y) for y in df["year"].dropna().unique().tolist()),
        "allowed_metrics": sorted(ALLOWED_METRICS.keys()),
        "allowed_group_by": sorted(ALLOWED_GROUP_BY),
        "allowed_charts": sorted(ALLOWED_CHARTS),
        "caveats": DATA_CAVEATS,
    }


@app.get("/overview")
def overview():
    df = get_df()
    top_cat = (
        df.groupby("category", observed=False)["engagement_score"]
        .mean()
        .sort_values(ascending=False)
    )
    return {
        "total_rows": int(len(df)),
        "unique_videos": int(df["video_id"].nunique()) if "video_id" in df.columns else int(len(df)),
        "countries_count": int(df["trending_country"].nunique()),
        "median_views": float(df["views"].median()),
        "mean_engagement_score": round(float(df["engagement_score"].mean()), 3),
        "top_engagement_category": str(top_cat.index[0]) if len(top_cat) else None,
        "caveats": DATA_CAVEATS,
    }


@app.post("/ask")
def ask(req: AskRequest):
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    plan = plan_query(prompt)
    result = execute_query(prompt, plan, df=get_df())
    return result


@app.get("/")
def serve_ui():
    ui_path = BASE_DIR / "app" / "index.html"
    if ui_path.exists():
        return FileResponse(ui_path)
    return {"message": "API running. Add app/index.html to serve the chat UI."}
