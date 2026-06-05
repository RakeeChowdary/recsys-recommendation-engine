"""
Data Cleaning & Feature Engineering Pipeline
Cleans raw data, engineers features for ML models
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import warnings, os
warnings.filterwarnings("ignore")

# ─── Data Cleaning ────────────────────────────────────────────────────────────
class DataCleaner:
    def __init__(self, data_dir="data/raw"):
        self.data_dir = data_dir

    def load(self):
        self.users    = pd.read_csv(f"{self.data_dir}/users.csv", parse_dates=["joined_date"])
        self.items    = pd.read_csv(f"{self.data_dir}/items.csv")
        self.ratings  = pd.read_csv(f"{self.data_dir}/ratings.csv", parse_dates=["timestamp"])
        self.sessions = pd.read_csv(f"{self.data_dir}/sessions.csv", parse_dates=["start_time"])
        print(f"📥 Loaded: {len(self.users)} users, {len(self.items)} items, "
              f"{len(self.ratings)} ratings, {len(self.sessions)} sessions")
        return self

    def clean_users(self):
        df = self.users.copy()
        df = df.drop_duplicates(subset="user_id")
        df["days_since_join"] = (pd.Timestamp("2025-01-01") - df["joined_date"]).dt.days
        # Encode subscription
        tier_map = {"free":0, "basic":1, "premium":2, "enterprise":3}
        df["subscription_level"] = df["subscription"].map(tier_map)
        churn_map = {"low":0, "medium":1, "high":2}
        df["churn_risk_num"] = df["churn_risk"].map(churn_map)
        self.users_clean = df
        print(f"✅ Users cleaned: {len(df)} rows, {df.isnull().sum().sum()} nulls")
        return self

    def clean_items(self):
        df = self.items.copy()
        df = df.drop_duplicates(subset="item_id")
        df["imdb_score"] = df["imdb_score"].clip(1, 10)
        df["popularity_score"] = df["popularity_score"].clip(0, 1)
        df["age_years"] = 2025 - df["release_year"]
        # Content type encoding
        ct_map = {"movie":0, "series":1, "documentary":2, "short":3}
        df["content_type_num"] = df["content_type"].map(ct_map)
        # Age rating encoding
        ar_map = {"G":0, "PG":1, "PG-13":2, "R":3, "NR":4}
        df["age_rating_num"] = df["age_rating"].map(ar_map)
        self.items_clean = df
        print(f"✅ Items cleaned: {len(df)} rows")
        return self

    def clean_ratings(self):
        df = self.ratings.copy()
        df = df.drop_duplicates(subset=["user_id","item_id"])
        df = df.dropna(subset=["rating"])
        df["rating"] = df["rating"].clip(1, 5)
        df["watch_pct"] = df["watch_pct"].clip(0, 1)
        # Implicit score: combined engagement signal
        df["implicit_score"] = (df["rating"] / 5) * 0.6 + df["watch_pct"] * 0.4
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["month"] = df["timestamp"].dt.month
        df["weekend"] = (df["day_of_week"] >= 5).astype(int)
        self.ratings_clean = df
        print(f"✅ Ratings cleaned: {len(df)} rows, sparsity={1 - len(df)/(len(self.users)*len(self.items)):.4f}")
        return self

    def clean_sessions(self):
        df = self.sessions.copy()
        df = df.drop_duplicates(subset="session_id")
        df["hour"] = df["start_time"].dt.hour
        df["day_of_week"] = df["start_time"].dt.dayofweek
        df["completion_rate"] = (df["items_played"] / df["items_viewed"].clip(1)).clip(0, 1)
        self.sessions_clean = df
        print(f"✅ Sessions cleaned: {len(df)} rows")
        return self

    def run(self):
        return self.load().clean_users().clean_items().clean_ratings().clean_sessions()


# ─── Feature Engineering ──────────────────────────────────────────────────────
class FeatureEngineer:
    def __init__(self, cleaner: DataCleaner):
        self.cleaner = cleaner
        self.scaler  = StandardScaler()
        self.le_user = LabelEncoder()
        self.le_item = LabelEncoder()

    def build_user_features(self):
        """Aggregate user-level features from ratings + sessions"""
        c = self.cleaner
        ratings  = c.ratings_clean
        sessions = c.sessions_clean
        users    = c.users_clean

        # Rating aggregates per user
        ur = ratings.groupby("user_id").agg(
            n_ratings        = ("rating","count"),
            avg_rating       = ("rating","mean"),
            rating_std       = ("rating","std"),
            avg_watch_pct    = ("watch_pct","mean"),
            pct_liked        = ("liked","mean"),
            pct_completed    = ("completed","mean"),
            n_devices_used   = ("device","nunique"),
            n_platforms_used = ("platform","nunique"),
            pref_evening     = ("hour", lambda x: (x >= 18).mean()),
            pref_weekend     = ("weekend","mean"),
        ).reset_index().fillna(0)

        # Session aggregates
        sr = sessions.groupby("user_id").agg(
            n_sessions       = ("session_id","count"),
            avg_session_dur  = ("duration_min","mean"),
            avg_items_viewed = ("items_viewed","mean"),
            avg_completion   = ("completion_rate","mean"),
            n_searches       = ("search_queries","sum"),
        ).reset_index().fillna(0)

        # Merge all
        self.user_features = (
            users.merge(ur, on="user_id", how="left")
                 .merge(sr, on="user_id", how="left")
                 .fillna(0)
        )
        print(f"🔧 User features: {self.user_features.shape}")
        return self

    def build_item_features(self):
        """Aggregate item-level features from ratings"""
        c = self.cleaner
        ratings = c.ratings_clean
        items   = c.items_clean

        ir = ratings.groupby("item_id").agg(
            n_ratings        = ("rating","count"),
            avg_rating       = ("rating","mean"),
            rating_std       = ("rating","std"),
            avg_watch_pct    = ("watch_pct","mean"),
            pct_liked        = ("liked","mean"),
            pct_completed    = ("completed","mean"),
        ).reset_index().fillna(0)

        self.item_features = items.merge(ir, on="item_id", how="left").fillna(0)
        print(f"🔧 Item features: {self.item_features.shape}")
        return self

    def build_interaction_matrix(self):
        """Build user-item matrix for CF models"""
        ratings = self.cleaner.ratings_clean
        users   = self.cleaner.users_clean
        items   = self.cleaner.items_clean

        # Encode IDs
        self.user_ids = users["user_id"].values
        self.item_ids = items["item_id"].values
        self.le_user.fit(self.user_ids)
        self.le_item.fit(self.item_ids)

        r = ratings.copy()
        r["u_idx"] = self.le_user.transform(r["user_id"])
        r["i_idx"] = self.le_item.transform(r["item_id"])

        # Sparse matrix
        from scipy.sparse import csr_matrix
        self.interaction_matrix = csr_matrix(
            (r["implicit_score"].values, (r["u_idx"].values, r["i_idx"].values)),
            shape=(len(self.user_ids), len(self.item_ids))
        )
        print(f"🔧 Interaction matrix: {self.interaction_matrix.shape}, "
              f"density={self.interaction_matrix.nnz / self.interaction_matrix.shape[0] / self.interaction_matrix.shape[1]:.4f}")

        self.ratings_encoded = r
        return self

    def build_content_features(self):
        """TF-IDF-like genre/tag features for content-based filtering"""
        items = self.cleaner.items_clean.copy()
        items["text"] = items["genres"].str.replace("|", " ") + " " + items["tags"].str.replace("|", " ")

        # Manual one-hot for genres
        all_genres = ["Action","Comedy","Drama","Thriller","Sci-Fi","Romance","Horror","Documentary","Animation","Fantasy"]
        for g in all_genres:
            items[f"genre_{g.lower().replace('-','_')}"] = items["genres"].str.contains(g).astype(float)

        # Numeric content features
        num_cols = ["imdb_score","popularity_score","duration_min","age_years",
                    "content_type_num","age_rating_num","release_year"] + \
                   [c for c in items.columns if c.startswith("genre_")]
        content_mat = items[num_cols].values
        self.content_feature_matrix = content_mat / (content_mat.max(axis=0) + 1e-9)
        self.content_feature_cols   = num_cols
        self.items_with_features    = items
        print(f"🔧 Content features: {self.content_feature_matrix.shape}")
        return self

    def train_test_split_ratings(self, test_size=0.2):
        r = self.ratings_encoded.copy()
        self.train_ratings, self.test_ratings = train_test_split(r, test_size=test_size, random_state=42)
        print(f"🔧 Train: {len(self.train_ratings)}, Test: {len(self.test_ratings)}")
        return self

    def run(self):
        return (self.build_user_features()
                    .build_item_features()
                    .build_interaction_matrix()
                    .build_content_features()
                    .train_test_split_ratings())

    def save(self, out_dir="data/processed"):
        os.makedirs(out_dir, exist_ok=True)
        self.user_features.to_csv(f"{out_dir}/user_features.csv", index=False)
        self.item_features.to_csv(f"{out_dir}/item_features.csv", index=False)
        self.ratings_encoded.to_csv(f"{out_dir}/ratings_encoded.csv", index=False)
        self.train_ratings.to_csv(f"{out_dir}/train_ratings.csv", index=False)
        self.test_ratings.to_csv(f"{out_dir}/test_ratings.csv", index=False)
        np.save(f"{out_dir}/content_features.npy", self.content_feature_matrix)
        print(f"💾 Saved processed data to {out_dir}/")


if __name__ == "__main__":
    import sys; sys.path.insert(0,".")
    from data.data_generator import generate_all
    generate_all()

    cleaner = DataCleaner().run()
    fe = FeatureEngineer(cleaner).run()
    fe.save()
    print("\n✅ Data pipeline complete!")