# 🎬 RecoSys — Personalized Recommendation Engine

Personalized recommendation system for E-Commerce / OTT platforms.
Built with Python, scikit-learn, FastAPI, and Streamlit.

## Quick Start
pip install -r requirements.txt
python train.py
streamlit run dashboard/app.py
uvicorn api.main:app --reload

## Models
- Popularity Baseline
- SVD Matrix Factorization
- NMF Collaborative Filtering
- Content-Based Filtering
- Neural Collaborative Filtering
- Hybrid Ensemble (production)

## Results
- Hit Rate@10: 60.7%
- Catalog Coverage: 49.6%