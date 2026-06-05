"""
FastAPI — Recommendation System REST API
Endpoints: /recommend, /similar-items, /similar-users, /trending, /health, /metrics
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import pickle, os, sys, json
import pandas as pd
import numpy as np

sys.path.insert(0, "..")

app = FastAPI(
    title="🎬 RecoSys API",
    description="Personalized Recommendation Engine for E-Commerce / OTT Platforms",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global State ─────────────────────────────────────────────────────────────
MODELS = {}
RATINGS_DF = None
USERS_DF = None
ITEMS_DF = None
INSIGHTS = {}


def load_artifacts():
    global MODELS, RATINGS_DF, USERS_DF, ITEMS_DF, INSIGHTS
    model_dir = "models/saved"
    model_names = ["popularity","svd","nmf","cbf","ncf","hybrid","le_user","le_item"]
    for name in model_names:
        path = f"{model_dir}/{name}.pkl"
        if os.path.exists(path):
            with open(path, "rb") as f:
                MODELS[name] = pickle.load(f)

    base = "data"
    if os.path.exists(f"{base}/raw/ratings.csv"):
        RATINGS_DF = pd.read_csv(f"{base}/raw/ratings.csv")
    if os.path.exists(f"{base}/raw/users.csv"):
        USERS_DF = pd.read_csv(f"{base}/raw/users.csv")
    if os.path.exists(f"{base}/raw/items.csv"):
        ITEMS_DF = pd.read_csv(f"{base}/raw/items.csv")
    if os.path.exists(f"{base}/results/insights.json"):
        with open(f"{base}/results/insights.json") as f:
            INSIGHTS = json.load(f)

    print(f"✅ Loaded {len(MODELS)} model artifacts")

load_artifacts()


# ─── Schemas ─────────────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    user_id: str
    n: int = 10
    model: str = "hybrid"
    exclude_seen: bool = True

class ItemSimilarityRequest(BaseModel):
    item_id: str
    n: int = 10

class RecommendResponse(BaseModel):
    user_id: str
    model: str
    recommendations: List[dict]
    total: int


# ─── Helpers ──────────────────────────────────────────────────────────────────
def get_user_history(user_id: str) -> List[str]:
    if RATINGS_DF is None: return []
    return RATINGS_DF[RATINGS_DF["user_id"] == user_id]["item_id"].tolist()

def enrich_items(item_ids: List[str]) -> List[dict]:
    """Add metadata to recommended item IDs"""
    if ITEMS_DF is None:
        return [{"item_id": iid, "rank": i+1} for i, iid in enumerate(item_ids)]
    enriched = []
    for rank, iid in enumerate(item_ids):
        row = ITEMS_DF[ITEMS_DF["item_id"] == iid]
        if len(row) > 0:
            r = row.iloc[0]
            enriched.append({
                "rank":         rank + 1,
                "item_id":      iid,
                "title":        str(r.get("title", iid)),
                "content_type": str(r.get("content_type", "")),
                "genres":       str(r.get("genres", "")),
                "imdb_score":   float(r.get("imdb_score", 0)),
                "release_year": int(r.get("release_year", 0)),
                "language":     str(r.get("language", "")),
                "duration_min": int(r.get("duration_min", 0)),
            })
        else:
            enriched.append({"rank": rank+1, "item_id": iid})
    return enriched


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "RecoSys API",
        "version": "1.0.0",
        "models_loaded": list(MODELS.keys()),
        "docs": "/docs"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models": list(MODELS.keys()),
        "data": {
            "users": len(USERS_DF) if USERS_DF is not None else 0,
            "items": len(ITEMS_DF) if ITEMS_DF is not None else 0,
            "ratings": len(RATINGS_DF) if RATINGS_DF is not None else 0,
        }
    }

@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    model_key = req.model
    if model_key not in MODELS:
        raise HTTPException(status_code=404, detail=f"Model '{model_key}' not found. Available: {list(MODELS.keys())}")

    model = MODELS[model_key]
    history = get_user_history(req.user_id) if req.exclude_seen else []

    try:
        recs = model.recommend(
            req.user_id,
            n=req.n,
            exclude_seen=history if req.exclude_seen else None,
            **({"user_history": history} if hasattr(model, 'cbf') else {})
        )
    except Exception as e:
        # Fallback to popularity
        pop = MODELS.get("popularity")
        recs = pop.recommend(req.user_id, n=req.n, exclude_seen=history) if pop else []

    enriched = enrich_items(recs)
    return RecommendResponse(
        user_id=req.user_id,
        model=model_key,
        recommendations=enriched,
        total=len(enriched)
    )

@app.get("/recommend/{user_id}")
def recommend_get(
    user_id: str,
    n: int = Query(10, ge=1, le=50),
    model: str = Query("hybrid"),
    exclude_seen: bool = Query(True)
):
    return recommend(RecommendRequest(user_id=user_id, n=n, model=model, exclude_seen=exclude_seen))

@app.post("/similar-items")
def similar_items(req: ItemSimilarityRequest):
    cbf = MODELS.get("cbf")
    if not cbf:
        raise HTTPException(status_code=503, detail="Content-based model not loaded")
    similar = cbf.get_similar_items(req.item_id, n=req.n)
    item_ids = [iid for iid, score in similar]
    enriched = enrich_items(item_ids)
    for i, (_, score) in enumerate(similar):
        if i < len(enriched):
            enriched[i]["similarity_score"] = round(score, 4)
    return {"item_id": req.item_id, "similar_items": enriched}

@app.get("/similar-items/{item_id}")
def similar_items_get(item_id: str, n: int = Query(10)):
    return similar_items(ItemSimilarityRequest(item_id=item_id, n=n))

@app.get("/similar-users/{user_id}")
def similar_users(user_id: str, n: int = Query(10)):
    svd = MODELS.get("svd")
    if not svd:
        raise HTTPException(status_code=503, detail="SVD model not loaded")
    similar = svd.get_similar_users(user_id, n=n)
    return {
        "user_id": user_id,
        "similar_users": [{"user_id": uid, "similarity": round(score, 4)} for uid, score in similar]
    }

@app.get("/trending")
def trending(n: int = Query(20), content_type: Optional[str] = None):
    pop = MODELS.get("popularity")
    if not pop or pop.popular_items is None:
        raise HTTPException(status_code=503, detail="Popularity model not loaded")
    items = pop.popular_items.head(n * 2)
    if ITEMS_DF is not None:
        items = items.merge(ITEMS_DF, on="item_id", how="left")
        if content_type:
            items = items[items["content_type"] == content_type]
    return {"trending": items.head(n).to_dict(orient="records")}

@app.get("/user/{user_id}")
def user_profile(user_id: str):
    if USERS_DF is None or RATINGS_DF is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    user = USERS_DF[USERS_DF["user_id"] == user_id]
    if user.empty:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")
    user_ratings = RATINGS_DF[RATINGS_DF["user_id"] == user_id]
    return {
        "user": user.iloc[0].to_dict(),
        "stats": {
            "n_ratings": len(user_ratings),
            "avg_rating": round(float(user_ratings["rating"].mean()), 3) if len(user_ratings) > 0 else 0,
            "avg_watch_pct": round(float(user_ratings["watch_pct"].mean()), 3) if len(user_ratings) > 0 else 0,
        }
    }

@app.get("/item/{item_id}")
def item_details(item_id: str):
    if ITEMS_DF is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    item = ITEMS_DF[ITEMS_DF["item_id"] == item_id]
    if item.empty:
        raise HTTPException(status_code=404, detail=f"Item {item_id} not found")
    item_ratings = RATINGS_DF[RATINGS_DF["item_id"] == item_id] if RATINGS_DF is not None else pd.DataFrame()
    return {
        "item": item.iloc[0].to_dict(),
        "stats": {
            "n_ratings": len(item_ratings),
            "avg_rating": round(float(item_ratings["rating"].mean()), 3) if len(item_ratings) > 0 else 0,
        }
    }

@app.get("/insights")
def insights():
    return INSIGHTS

@app.get("/models")
def list_models():
    return {
        "available_models": [k for k in MODELS.keys() if k not in ("le_user","le_item")],
        "descriptions": {
            "popularity": "Popularity-based ranking — strong cold-start baseline",
            "svd": "SVD Matrix Factorization — classic collaborative filtering",
            "nmf": "Non-negative Matrix Factorization — implicit feedback CF",
            "cbf": "Content-Based Filtering — item similarity via features",
            "ncf": "Neural Collaborative Filtering — MLP over user/item embeddings",
            "hybrid": "Hybrid Ensemble — weighted combination of all models",
        }
    }

@app.get("/metrics")
def evaluation_metrics():
    import os
    path = "data/results/evaluation.csv"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Run train.py first")
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)