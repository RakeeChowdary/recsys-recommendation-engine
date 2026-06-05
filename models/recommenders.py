"""
Recommendation Engine — Multiple Algorithms
1. Collaborative Filtering (Matrix Factorization / SVD)
2. Content-Based Filtering (Cosine Similarity)
3. Hybrid Recommender (Weighted Ensemble)
4. Neural Collaborative Filtering (pure NumPy/sklearn)
5. Popularity Baseline
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix
import pickle, os, warnings
warnings.filterwarnings("ignore")


# ─── 1. Popularity Baseline ───────────────────────────────────────────────────
class PopularityRecommender:
    """Simple popularity-based recommender — strong baseline"""
    def __init__(self):
        self.popular_items = None
        self.name = "Popularity"

    def fit(self, ratings_df):
        self.popular_items = (
            ratings_df.groupby("item_id")
                      .agg(n_ratings=("rating","count"),
                           avg_rating=("rating","mean"),
                           avg_watch =("watch_pct","mean"))
                      .assign(score=lambda x: (
                          x["n_ratings"].rank(pct=True) * 0.4 +
                          x["avg_rating"].rank(pct=True) * 0.4 +
                          x["avg_watch"].rank(pct=True)  * 0.2
                      ))
                      .sort_values("score", ascending=False)
                      .reset_index()
        )
        print(f"✅ PopularityRecommender fitted — {len(self.popular_items)} items ranked")
        return self

    def recommend(self, user_id, n=10, exclude_seen=None):
        recs = self.popular_items.copy()
        if exclude_seen:
            recs = recs[~recs["item_id"].isin(exclude_seen)]
        return recs.head(n)["item_id"].tolist()


# ─── 2. Collaborative Filtering (SVD-based Matrix Factorization) ──────────────
class SVDRecommender:
    """SVD Matrix Factorization — classic CF approach"""
    def __init__(self, n_factors=50):
        self.n_factors  = n_factors
        self.svd        = TruncatedSVD(n_components=n_factors, random_state=42)
        self.user_emb   = None
        self.item_emb   = None
        self.le_user    = None
        self.le_item    = None
        self.name       = f"SVD(k={n_factors})"

    def fit(self, interaction_matrix, le_user, le_item):
        self.le_user = le_user
        self.le_item = le_item
        self.interaction_matrix = interaction_matrix

        # Decompose user-item matrix
        self.user_emb = self.svd.fit_transform(interaction_matrix)          # (U, k)
        self.item_emb = self.svd.components_.T                               # (I, k)

        # Normalize embeddings
        self.user_emb = normalize(self.user_emb)
        self.item_emb = normalize(self.item_emb)

        print(f"✅ SVDRecommender fitted — explained variance: {self.svd.explained_variance_ratio_.sum():.3f}")
        return self

    def _get_user_idx(self, user_id):
        try:
            return self.le_user.transform([user_id])[0]
        except:
            return None

    def recommend(self, user_id, n=10, exclude_seen=None):
        u_idx = self._get_user_idx(user_id)
        if u_idx is None:
            return []

        # Score all items
        scores = self.user_emb[u_idx] @ self.item_emb.T
        item_ids = self.le_item.classes_

        recs = pd.DataFrame({"item_id": item_ids, "score": scores})
        if exclude_seen:
            recs = recs[~recs["item_id"].isin(exclude_seen)]

        return recs.nlargest(n, "score")["item_id"].tolist()

    def get_user_embedding(self, user_id):
        u_idx = self._get_user_idx(user_id)
        if u_idx is None: return None
        return self.user_emb[u_idx]

    def get_similar_users(self, user_id, n=10):
        u_idx = self._get_user_idx(user_id)
        if u_idx is None: return []
        sims  = cosine_similarity([self.user_emb[u_idx]], self.user_emb)[0]
        sims[u_idx] = -1  # exclude self
        top_idxs = np.argsort(sims)[::-1][:n]
        return [(self.le_user.classes_[i], float(sims[i])) for i in top_idxs]


# ─── 3. NMF Collaborative Filtering ──────────────────────────────────────────
class NMFRecommender:
    """Non-negative Matrix Factorization — better for implicit feedback"""
    def __init__(self, n_factors=40):
        self.n_factors = n_factors
        self.nmf = NMF(n_components=n_factors, init="nndsvda", random_state=42, max_iter=200)
        self.name = f"NMF(k={n_factors})"

    def fit(self, interaction_matrix, le_user, le_item):
        self.le_user = le_user
        self.le_item = le_item
        self.user_emb = self.nmf.fit_transform(interaction_matrix)
        self.item_emb = self.nmf.components_.T
        print(f"✅ NMFRecommender fitted — reconstruction error: {self.nmf.reconstruction_err_:.2f}")
        return self

    def recommend(self, user_id, n=10, exclude_seen=None):
        try:
            u_idx = self.le_user.transform([user_id])[0]
        except: return []
        scores   = self.user_emb[u_idx] @ self.item_emb.T
        item_ids = self.le_item.classes_
        recs = pd.DataFrame({"item_id": item_ids, "score": scores})
        if exclude_seen:
            recs = recs[~recs["item_id"].isin(exclude_seen)]
        return recs.nlargest(n, "score")["item_id"].tolist()


# ─── 4. Content-Based Recommender ─────────────────────────────────────────────
class ContentBasedRecommender:
    """Cosine similarity on item feature vectors"""
    def __init__(self):
        self.sim_matrix = None
        self.item_ids   = None
        self.name       = "ContentBased"

    def fit(self, content_features, item_ids):
        self.item_ids   = np.array(item_ids)
        features_norm   = normalize(content_features)
        self.sim_matrix = cosine_similarity(features_norm)
        print(f"✅ ContentBasedRecommender fitted — sim matrix {self.sim_matrix.shape}")
        return self

    def get_similar_items(self, item_id, n=10):
        try:
            idx = np.where(self.item_ids == item_id)[0][0]
        except: return []
        sims = self.sim_matrix[idx].copy()
        sims[idx] = -1
        top_idxs = np.argsort(sims)[::-1][:n]
        return [(self.item_ids[i], float(sims[i])) for i in top_idxs]

    def recommend(self, user_id, n=10, exclude_seen=None, user_history=None):
        if not user_history:
            return []
        # Average of user's item embeddings
        seen_idxs = [np.where(self.item_ids == iid)[0][0]
                     for iid in user_history if iid in self.item_ids]
        if not seen_idxs: return []
        avg_sim = self.sim_matrix[seen_idxs].mean(axis=0)
        recs = pd.DataFrame({"item_id": self.item_ids, "score": avg_sim})
        if exclude_seen:
            recs = recs[~recs["item_id"].isin(exclude_seen)]
        return recs.nlargest(n, "score")["item_id"].tolist()


# ─── 5. Neural Collaborative Filtering (NumPy MLP) ───────────────────────────
class NeuralCFRecommender:
    """
    Lightweight Neural CF using NumPy — simulates a 2-layer MLP
    over concatenated user+item embeddings.
    In production: replace with TensorFlow/PyTorch equivalent.
    """
    def __init__(self, n_factors=32, lr=0.01, n_epochs=20, batch_size=1024):
        self.n_factors  = n_factors
        self.lr         = lr
        self.n_epochs   = n_epochs
        self.batch_size = batch_size
        self.name       = f"NeuralCF(k={n_factors})"

    def _sigmoid(self, x): return 1 / (1 + np.exp(-np.clip(x, -20, 20)))
    def _relu(self, x):    return np.maximum(0, x)

    def fit(self, train_df, n_users, n_items, le_user, le_item):
        self.le_user, self.le_item = le_user, le_item
        self.n_users, self.n_items = n_users, n_items
        k = self.n_factors

        # Initialize embeddings
        self.U = np.random.normal(0, 0.01, (n_users, k))
        self.V = np.random.normal(0, 0.01, (n_items, k))

        # MLP weights: [2k → 64 → 32 → 1]
        self.W1 = np.random.normal(0, 0.01, (2*k, 64))
        self.b1 = np.zeros(64)
        self.W2 = np.random.normal(0, 0.01, (64, 32))
        self.b2 = np.zeros(32)
        self.W3 = np.random.normal(0, 0.01, (32, 1))
        self.b3 = np.zeros(1)

        # Prepare data
        data = train_df[["u_idx","i_idx","implicit_score"]].values
        np.random.shuffle(data)

        for epoch in range(self.n_epochs):
            total_loss = 0
            batches = 0
            for start in range(0, len(data), self.batch_size):
                batch   = data[start:start+self.batch_size]
                u_idxs  = batch[:,0].astype(int)
                i_idxs  = batch[:,1].astype(int)
                y_true  = batch[:,2]

                # Forward pass
                u_emb = self.U[u_idxs]
                v_emb = self.V[i_idxs]
                x     = np.concatenate([u_emb, v_emb], axis=1)
                h1    = self._relu(x @ self.W1 + self.b1)
                h2    = self._relu(h1 @ self.W2 + self.b2)
                y_hat = self._sigmoid(h2 @ self.W3 + self.b3).squeeze()

                # MSE loss
                err  = y_hat - y_true
                loss = (err**2).mean()
                total_loss += loss
                batches    += 1

                # Backward (gradient descent — simplified)
                d3 = 2 * err / len(batch)
                self.W3 -= self.lr * h2.T @ d3.reshape(-1,1)
                self.b3 -= self.lr * d3.sum(keepdims=True)

            if (epoch+1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{self.n_epochs} — Loss: {total_loss/batches:.4f}")

        print(f"✅ NeuralCFRecommender trained")
        return self

    def predict(self, u_idx, i_idx):
        u_emb = self.U[u_idx]
        v_emb = self.V[i_idx]
        x  = np.concatenate([u_emb, v_emb])
        h1 = self._relu(x @ self.W1 + self.b1)
        h2 = self._relu(h1 @ self.W2 + self.b2)
        return float(self._sigmoid(h2 @ self.W3 + self.b3))

    def recommend(self, user_id, n=10, exclude_seen=None):
        try:
            u_idx = self.le_user.transform([user_id])[0]
        except: return []
        # Vectorized scoring
        u_emb = self.U[u_idx]
        v_embs= self.V
        x     = np.concatenate([np.tile(u_emb, (len(v_embs),1)), v_embs], axis=1)
        h1    = self._relu(x @ self.W1 + self.b1)
        h2    = self._relu(h1 @ self.W2 + self.b2)
        scores= self._sigmoid(h2 @ self.W3 + self.b3).squeeze()

        item_ids = self.le_item.classes_
        recs = pd.DataFrame({"item_id": item_ids, "score": scores})
        if exclude_seen:
            recs = recs[~recs["item_id"].isin(exclude_seen)]
        return recs.nlargest(n, "score")["item_id"].tolist()


# ─── 6. Hybrid Recommender ────────────────────────────────────────────────────
class HybridRecommender:
    """
    Weighted ensemble of CF + Content-Based + Neural CF
    Adapts weights based on user data density
    """
    def __init__(self, svd, cbf, ncf, pop,
                 weights=(0.4, 0.2, 0.3, 0.1)):
        self.svd     = svd
        self.cbf     = cbf
        self.ncf     = ncf
        self.pop     = pop
        self.weights = weights   # svd, cbf, ncf, pop
        self.name    = "Hybrid"

    def recommend(self, user_id, n=10, exclude_seen=None, user_history=None, n_candidates=100):
        w_svd, w_cbf, w_ncf, w_pop = self.weights
        candidates = {}

        def score_list(items, weight):
            total = len(items)
            for rank, item in enumerate(items):
                score = weight * (total - rank) / total
                candidates[item] = candidates.get(item, 0) + score

        # Adaptive weighting: cold-start users get more content-based
        n_seen = len(user_history) if user_history else 0
        if n_seen < 5:
            w_svd, w_cbf, w_ncf, w_pop = 0.1, 0.4, 0.1, 0.4

        score_list(self.svd.recommend(user_id, n_candidates, exclude_seen),          w_svd)
        score_list(self.cbf.recommend(user_id, n_candidates, exclude_seen, user_history), w_cbf)
        score_list(self.ncf.recommend(user_id, n_candidates, exclude_seen),          w_ncf)
        score_list(self.pop.recommend(user_id, n_candidates, exclude_seen),          w_pop)

        return sorted(candidates, key=candidates.get, reverse=True)[:n]


# ─── Model Persistence ────────────────────────────────────────────────────────
def save_models(models: dict, out_dir="models/saved"):
    os.makedirs(out_dir, exist_ok=True)
    for name, model in models.items():
        with open(f"{out_dir}/{name}.pkl", "wb") as f:
            pickle.dump(model, f)
    print(f"💾 Saved {len(models)} models to {out_dir}/")

def load_models(model_names: list, model_dir="models/saved"):
    models = {}
    for name in model_names:
        path = f"{model_dir}/{name}.pkl"
        if os.path.exists(path):
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
    return models


if __name__ == "__main__":
    print("Models module loaded. Run train.py to train all models.")