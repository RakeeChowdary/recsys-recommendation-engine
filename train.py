"""
Training Pipeline — Orchestrates data generation, preprocessing, model training, evaluation
Run: python train.py
"""
import sys, os, time, json
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings("ignore")

def run_pipeline():
    print("="*70)
    print("🚀 RECOMMENDATION SYSTEM — FULL TRAINING PIPELINE")
    print("="*70)

    # ── Step 1: Generate Data ────────────────────────────────────────────────
    print("\n[1/6] 📦 Data Collection & Generation")
    from data.data_generator import generate_all
    users, items, ratings, sessions = generate_all()

    # ── Step 2: Clean & Engineer Features ────────────────────────────────────
    print("\n[2/6] 🧹 Data Cleaning & Feature Engineering")
    from data.preprocessing import DataCleaner, FeatureEngineer
    cleaner = DataCleaner().run()
    fe = FeatureEngineer(cleaner).run()
    fe.save()

    # ── Step 3: Train Models ──────────────────────────────────────────────────
    print("\n[3/6] 🤖 Training Models")
    from models.recommenders import (
        PopularityRecommender, SVDRecommender, NMFRecommender,
        ContentBasedRecommender, NeuralCFRecommender, HybridRecommender,
        save_models
    )

    # Popularity
    t0 = time.time()
    pop = PopularityRecommender().fit(cleaner.ratings_clean)
    print(f"   PopularityRecommender: {time.time()-t0:.1f}s")

    # SVD
    t0 = time.time()
    svd = SVDRecommender(n_factors=50).fit(fe.interaction_matrix, fe.le_user, fe.le_item)
    print(f"   SVDRecommender:        {time.time()-t0:.1f}s")

    # NMF
    t0 = time.time()
    nmf = NMFRecommender(n_factors=40).fit(fe.interaction_matrix, fe.le_user, fe.le_item)
    print(f"   NMFRecommender:        {time.time()-t0:.1f}s")

    # Content-Based
    t0 = time.time()
    cbf = ContentBasedRecommender().fit(
        fe.content_feature_matrix,
        fe.items_with_features["item_id"].values
    )
    print(f"   ContentBasedRecommender: {time.time()-t0:.1f}s")

    # Neural CF
    t0 = time.time()
    ncf = NeuralCFRecommender(n_factors=32, lr=0.005, n_epochs=10).fit(
        fe.train_ratings,
        len(fe.le_user.classes_),
        len(fe.le_item.classes_),
        fe.le_user, fe.le_item
    )
    print(f"   NeuralCFRecommender:   {time.time()-t0:.1f}s")

    # Hybrid
    hybrid = HybridRecommender(svd, cbf, ncf, pop, weights=(0.35, 0.2, 0.35, 0.1))
    hybrid.name = "Hybrid"
    print("   HybridRecommender:     assembled ✅")

    # ── Step 4: Save Models ───────────────────────────────────────────────────
    print("\n[4/6] 💾 Saving Models")
    os.makedirs("models/saved", exist_ok=True)
    model_bundle = {
        "popularity": pop,
        "svd":        svd,
        "nmf":        nmf,
        "cbf":        cbf,
        "ncf":        ncf,
        "hybrid":     hybrid,
        "le_user":    fe.le_user,
        "le_item":    fe.le_item,
    }
    for name, obj in model_bundle.items():
        with open(f"models/saved/{name}.pkl", "wb") as f:
            pickle.dump(obj, f)
    print(f"   Saved {len(model_bundle)} model artifacts")

    # ── Step 5: Evaluate ──────────────────────────────────────────────────────
    print("\n[5/6] 📊 Model Evaluation")
    from models.evaluation import ModelEvaluator, print_evaluation_report

    evaluator = ModelEvaluator(fe.test_ratings, fe.le_item.classes_)

    all_results = []
    for model in [pop, svd, nmf, ncf, hybrid]:
        df = evaluator.evaluate(model, fe.train_ratings, n_users=150, k_values=(5, 10))
        all_results.append(df)

    eval_df = pd.concat(all_results, ignore_index=True)
    os.makedirs("data/results", exist_ok=True)
    eval_df.to_csv("data/results/evaluation.csv", index=False)
    print_evaluation_report(eval_df[eval_df["k"] == 10])

    # ── Step 6: Business Insights ─────────────────────────────────────────────
    print("\n[6/6] 💡 Generating Business Insights")
    insights = generate_insights(cleaner, fe)
    with open("data/results/insights.json", "w") as f:
        json.dump(insights, f, indent=2, default=str)
    print("   Business insights saved to data/results/insights.json")

    print("\n" + "="*70)
    print("✅ PIPELINE COMPLETE — All models trained and evaluated!")
    print("▶  Run: streamlit run dashboard/app.py")
    print("▶  Run: uvicorn api.main:app --reload")
    print("="*70)
    return model_bundle, eval_df, insights


def generate_insights(cleaner, fe):
    """Generate actionable business insights from the data"""
    r = cleaner.ratings_clean
    u = cleaner.users_clean
    i = cleaner.items_clean

    # Top genres by engagement
    item_genre = i[["item_id","genres"]].copy()
    item_genre["genres"] = item_genre["genres"].str.split("|")
    genre_exp = item_genre.explode("genres")
    genre_ratings = r.merge(genre_exp, on="item_id")
    top_genres = (genre_ratings.groupby("genres")["rating"].mean()
                               .sort_values(ascending=False).head(5).to_dict())

    # Platform usage
    platform_usage = r.groupby("platform").agg(
        n_interactions=("rating","count"),
        avg_rating=("rating","mean"),
        avg_watch=("watch_pct","mean")
    ).round(3).to_dict(orient="index")

    # Churn analysis
    churn = u.groupby("churn_risk").agg(
        n_users=("user_id","count"),
        avg_sessions=("total_sessions","mean"),
        avg_session_min=("avg_session_min","mean")
    ).round(2).to_dict(orient="index")

    # Peak hours
    hour_engagement = r.groupby("hour")["implicit_score"].mean().round(4).to_dict()

    # Content type performance
    ct_perf = r.merge(i[["item_id","content_type"]], on="item_id").groupby("content_type").agg(
        avg_rating=("rating","mean"),
        avg_watch=("watch_pct","mean"),
        n_interactions=("rating","count")
    ).round(3).to_dict(orient="index")

    # Subscription tier value
    sub_value = u.groupby("subscription")["total_sessions"].mean().round(2).to_dict()

    return {
        "top_genres_by_rating": top_genres,
        "platform_performance": platform_usage,
        "churn_analysis": churn,
        "peak_engagement_hours": hour_engagement,
        "content_type_performance": ct_perf,
        "sessions_by_tier": sub_value,
        "dataset_stats": {
            "total_users": int(len(u)),
            "total_items": int(len(i)),
            "total_ratings": int(len(r)),
            "data_sparsity": round(1 - len(r) / (len(u) * len(i)), 6),
            "avg_rating": round(float(r["rating"].mean()), 3),
            "avg_watch_pct": round(float(r["watch_pct"].mean()), 3),
        }
    }


if __name__ == "__main__":
    run_pipeline()