"""
Model Evaluation — Precision@K, Recall@K, NDCG@K, MAP, Coverage, Diversity
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")


def precision_at_k(recommended, relevant, k):
    rec_k = set(recommended[:k])
    rel   = set(relevant)
    return len(rec_k & rel) / k if k > 0 else 0.0

def recall_at_k(recommended, relevant, k):
    rec_k = set(recommended[:k])
    rel   = set(relevant)
    return len(rec_k & rel) / len(rel) if rel else 0.0

def ndcg_at_k(recommended, relevant, k):
    rel = set(relevant)
    dcg = sum((1 / np.log2(i + 2)) for i, item in enumerate(recommended[:k]) if item in rel)
    ideal_hits = min(len(rel), k)
    idcg = sum(1 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0

def average_precision(recommended, relevant):
    rel = set(relevant)
    hits, running_sum = 0, 0.0
    for i, item in enumerate(recommended):
        if item in rel:
            hits += 1
            running_sum += hits / (i + 1)
    return running_sum / len(rel) if rel else 0.0

def hit_rate_at_k(recommended, relevant, k):
    return 1.0 if set(recommended[:k]) & set(relevant) else 0.0

def coverage(all_recommendations, total_items):
    covered = set(item for recs in all_recommendations for item in recs)
    return len(covered) / total_items

def intra_list_diversity(recommendations, similarity_fn):
    if len(recommendations) < 2:
        return 0.0
    n = len(recommendations)
    div_sum = 0.0
    count = 0
    for i in range(n):
        for j in range(i+1, n):
            sim = similarity_fn(recommendations[i], recommendations[j])
            div_sum += (1 - sim)
            count += 1
    return div_sum / count if count > 0 else 0.0


class ModelEvaluator:
    """Evaluate recommender models on a test set"""

    def __init__(self, ratings_df, item_ids):
        self.ratings   = ratings_df
        self.item_ids  = item_ids
        self.n_items   = len(item_ids)

    def _get_user_ground_truth(self, user_id, threshold=0.5):
        """Items the user liked (implicit_score > threshold)"""
        user_data = self.ratings[self.ratings["user_id"] == user_id]
        return user_data[user_data["implicit_score"] > threshold]["item_id"].tolist()

    def _get_user_history(self, user_id, train_ratings):
        return train_ratings[train_ratings["user_id"] == user_id]["item_id"].tolist()

    def evaluate(self, model, train_ratings, n_users=200, k_values=(5, 10, 20)):
        """Full evaluation across multiple k values"""
        test_users = self.ratings["user_id"].unique()
        # Sample users that appear in both train and test
        train_users = set(train_ratings["user_id"].unique())
        eval_users  = [u for u in test_users if u in train_users]
        np.random.shuffle(eval_users)
        eval_users  = eval_users[:n_users]

        results = {k: {"precision":[], "recall":[], "ndcg":[], "ap":[], "hit_rate":[]}
                   for k in k_values}
        all_recs = []

        for user_id in eval_users:
            history  = self._get_user_history(user_id, train_ratings)
            relevant = self._get_user_ground_truth(user_id)
            if not relevant: continue

            # Get recommendations
            try:
                if hasattr(model, 'recommend'):
                    recs = model.recommend(user_id, n=max(k_values), exclude_seen=history,
                                           user_history=history if hasattr(model, 'cbf') else None)
                else:
                    recs = []
            except:
                recs = []

            if not recs: continue
            all_recs.append(recs)

            for k in k_values:
                results[k]["precision"].append(precision_at_k(recs, relevant, k))
                results[k]["recall"].append(recall_at_k(recs, relevant, k))
                results[k]["ndcg"].append(ndcg_at_k(recs, relevant, k))
                results[k]["ap"].append(average_precision(recs, relevant))
                results[k]["hit_rate"].append(hit_rate_at_k(recs, relevant, k))

        # Aggregate
        summary = []
        for k in k_values:
            r = results[k]
            summary.append({
                "model":       model.name,
                "k":           k,
                "precision@k": np.mean(r["precision"]),
                "recall@k":    np.mean(r["recall"]),
                "ndcg@k":      np.mean(r["ndcg"]),
                "map":         np.mean(r["ap"]),
                "hit_rate@k":  np.mean(r["hit_rate"]),
                "coverage":    coverage(all_recs, self.n_items),
                "n_eval_users":len(r["precision"]),
            })

        return pd.DataFrame(summary)

    def rmse(self, model, test_df):
        """RMSE on rating prediction"""
        preds, truths = [], []
        for _, row in test_df.head(500).iterrows():
            try:
                if hasattr(model, 'predict'):
                    u = model.le_user.transform([row["user_id"]])[0]
                    i = model.le_item.transform([row["item_id"]])[0]
                    pred = model.predict(u, i) * 5
                    preds.append(pred)
                    truths.append(row["rating"])
            except: pass
        if not preds: return float("nan")
        return float(np.sqrt(mean_squared_error(truths, preds)))

    def compare_models(self, models: list, train_ratings, k=10, n_users=100):
        """Compare multiple models at k=10"""
        results = []
        for model in models:
            print(f"  Evaluating {model.name}...")
            df = self.evaluate(model, train_ratings, n_users=n_users, k_values=(k,))
            results.append(df[df["k"] == k])
        return pd.concat(results, ignore_index=True)


def print_evaluation_report(eval_df):
    print("\n" + "="*80)
    print("📊 MODEL EVALUATION REPORT")
    print("="*80)
    for _, row in eval_df.iterrows():
        print(f"\n🤖 Model: {row['model']} | k={row['k']}")
        print(f"   Precision@{row['k']}: {row['precision@k']:.4f}")
        print(f"   Recall@{row['k']}:    {row['recall@k']:.4f}")
        print(f"   NDCG@{row['k']}:      {row['ndcg@k']:.4f}")
        print(f"   MAP:              {row['map']:.4f}")
        print(f"   Hit Rate@{row['k']}:  {row['hit_rate@k']:.4f}")
        print(f"   Coverage:         {row['coverage']:.4f}")


if __name__ == "__main__":
    print("Evaluation module loaded. Run train.py to trigger full evaluation.")