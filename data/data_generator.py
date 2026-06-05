"""
Data Collection & Synthetic Dataset Generator
Generates realistic e-commerce / OTT platform interaction data
"""
import numpy as np
import pandas as pd
import random
import json
from datetime import datetime, timedelta
import os

np.random.seed(42)
random.seed(42)

# ─── Constants ────────────────────────────────────────────────────────────────
N_USERS     = 2000
N_ITEMS     = 500
N_RATINGS   = 80_000
N_SESSIONS  = 15_000

GENRES = ["Action","Comedy","Drama","Thriller","Sci-Fi","Romance","Horror","Documentary","Animation","Fantasy"]
TAGS   = ["award-winning","blockbuster","indie","classic","trending","critically-acclaimed","cult-favorite","family-friendly","dark","feel-good"]
PLATFORMS = ["web","mobile","tablet","smart-tv"]
DEVICES   = ["iOS","Android","Windows","macOS","Linux","FireTV","Roku","AppleTV"]

# ─── Users ────────────────────────────────────────────────────────────────────
def generate_users(n=N_USERS):
    age_groups = np.random.choice(["18-24","25-34","35-44","45-54","55+"], n, p=[0.2,0.3,0.25,0.15,0.1])
    genders    = np.random.choice(["M","F","Non-binary"], n, p=[0.48,0.48,0.04])
    locations  = np.random.choice(["North","South","East","West","Central"], n)
    tiers      = np.random.choice(["free","basic","premium","enterprise"], n, p=[0.4,0.3,0.2,0.1])
    joined     = [datetime(2020,1,1) + timedelta(days=random.randint(0,1800)) for _ in range(n)]
    pref_genres= [random.sample(GENRES, random.randint(2,5)) for _ in range(n)]

    return pd.DataFrame({
        "user_id":       [f"U{i:05d}" for i in range(n)],
        "age_group":     age_groups,
        "gender":        genders,
        "location":      locations,
        "subscription":  tiers,
        "joined_date":   joined,
        "pref_genres":   ["|".join(g) for g in pref_genres],
        "total_sessions":np.random.negative_binomial(5, 0.3, n).clip(1, 500),
        "avg_session_min":np.random.gamma(3, 20, n).clip(5, 240).round(1),
        "churn_risk":    np.random.choice(["low","medium","high"], n, p=[0.5,0.3,0.2]),
    })

# ─── Items (Movies/Shows) ─────────────────────────────────────────────────────
def generate_items(n=N_ITEMS):
    content_types = np.random.choice(["movie","series","documentary","short"], n, p=[0.5,0.3,0.15,0.05])
    release_years = np.random.randint(1990, 2025, n)
    item_genres   = [random.sample(GENRES, random.randint(1,3)) for _ in range(n)]
    item_tags     = [random.sample(TAGS, random.randint(2,5)) for _ in range(n)]
    ratings       = np.random.beta(7, 3, n) * 4 + 1  # skewed toward 4-5

    durations = []
    for ct in content_types:
        if ct == "movie":      durations.append(random.randint(80, 180))
        elif ct == "series":   durations.append(random.randint(20, 60))
        elif ct == "documentary": durations.append(random.randint(45, 120))
        else:                  durations.append(random.randint(5, 30))

    languages = np.random.choice(["English","Hindi","Spanish","French","Korean","Japanese","Tamil","Telugu"],
                                  n, p=[0.4,0.15,0.1,0.07,0.1,0.07,0.06,0.05])

    return pd.DataFrame({
        "item_id":        [f"I{i:05d}" for i in range(n)],
        "title":          [f"Title_{i:04d}" for i in range(n)],
        "content_type":   content_types,
        "genres":         ["|".join(g) for g in item_genres],
        "tags":           ["|".join(t) for t in item_tags],
        "release_year":   release_years,
        "duration_min":   durations,
        "language":       languages,
        "imdb_score":     ratings.round(1),
        "popularity_score": np.random.exponential(0.3, n).clip(0, 1).round(3),
        "age_rating":     np.random.choice(["G","PG","PG-13","R","NR"], n, p=[0.1,0.2,0.35,0.3,0.05]),
    })

# ─── Ratings / Interactions ───────────────────────────────────────────────────
def generate_ratings(users_df, items_df, n=N_RATINGS):
    user_ids = users_df["user_id"].values
    item_ids = items_df["item_id"].values
    item_pop = items_df["popularity_score"].values

    # Popularity-biased item sampling
    item_probs = item_pop / item_pop.sum()
    sampled_items = np.random.choice(item_ids, n, p=item_probs)
    sampled_users = np.random.choice(user_ids, n)

    timestamps = [datetime(2022,1,1) + timedelta(seconds=random.randint(0, 3*365*86400)) for _ in range(n)]
    ratings    = np.random.choice([1,2,3,4,5], n, p=[0.05,0.08,0.15,0.35,0.37])
    watch_pct  = np.random.beta(3, 1.5, n).clip(0.05, 1.0).round(2)
    devices    = np.random.choice(DEVICES, n)
    platforms  = np.random.choice(PLATFORMS, n)

    df = pd.DataFrame({
        "rating_id":   range(n),
        "user_id":     sampled_users,
        "item_id":     sampled_items,
        "rating":      ratings,
        "watch_pct":   watch_pct,
        "timestamp":   timestamps,
        "device":      devices,
        "platform":    platforms,
        "liked":       (ratings >= 4).astype(int),
        "completed":   (watch_pct >= 0.85).astype(int),
    })
    return df.drop_duplicates(subset=["user_id","item_id"])

# ─── Sessions ────────────────────────────────────────────────────────────────
def generate_sessions(users_df, items_df, n=N_SESSIONS):
    user_ids = users_df["user_id"].values
    item_ids = items_df["item_id"].values

    return pd.DataFrame({
        "session_id":     [f"S{i:06d}" for i in range(n)],
        "user_id":        np.random.choice(user_ids, n),
        "start_time":     [datetime(2022,1,1) + timedelta(seconds=random.randint(0, 3*365*86400)) for _ in range(n)],
        "duration_min":   np.random.gamma(2, 25, n).clip(1, 360).round(1),
        "items_viewed":   np.random.randint(1, 20, n),
        "items_played":   np.random.randint(0, 10, n),
        "search_queries": np.random.randint(0, 5, n),
        "platform":       np.random.choice(PLATFORMS, n),
        "device":         np.random.choice(DEVICES, n),
        "exit_reason":    np.random.choice(["content_end","user_exit","timeout","error"], n, p=[0.4,0.45,0.1,0.05]),
    })

# ─── Main ─────────────────────────────────────────────────────────────────────
def generate_all():
    print("🔄 Generating synthetic dataset...")
    os.makedirs("data/raw", exist_ok=True)

    users   = generate_users()
    items   = generate_items()
    ratings = generate_ratings(users, items)
    sessions= generate_sessions(users, items)

    users.to_csv("data/raw/users.csv", index=False)
    items.to_csv("data/raw/items.csv", index=False)
    ratings.to_csv("data/raw/ratings.csv", index=False)
    sessions.to_csv("data/raw/sessions.csv", index=False)

    print(f"✅ Users:    {len(users):,}")
    print(f"✅ Items:    {len(items):,}")
    print(f"✅ Ratings:  {len(ratings):,}")
    print(f"✅ Sessions: {len(sessions):,}")
    print(f"📁 Saved to data/raw/")
    return users, items, ratings, sessions

if __name__ == "__main__":
    generate_all()