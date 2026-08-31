import pandas as pd
import numpy as np
import joblib
import os
import sys

# Tambahkan root directory ke path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from src.hybrid import HybridHotelRecommender

os.makedirs("models", exist_ok=True)

print("--- PELATIHAN ULANG MODEL ---")
hotels_df = pd.read_csv("data/processed/hotels.csv")
ratings_df = pd.read_csv("data/processed/ratings.csv")

# 1. Content-Based
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(hotels_df['content_features'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# 2. Collaborative
user_item_matrix = ratings_df.pivot(index='user_id', columns='hotel_id', values='rating').fillna(0)
n_components = min(20, user_item_matrix.shape[1] - 1)
svd = TruncatedSVD(n_components=n_components, random_state=42)
matrix_svd = svd.fit_transform(user_item_matrix)
predicted_ratings_matrix = np.dot(matrix_svd, svd.components_)
predicted_ratings_df = pd.DataFrame(
    predicted_ratings_matrix, 
    index=user_item_matrix.index, 
    columns=user_item_matrix.columns
)

# 3. Simpan Model
model_engine = HybridHotelRecommender(hotels_df, cosine_sim, predicted_ratings_df)
joblib.dump(model_engine, "models/hybrid_recommender.joblib")
print("✅ Model baru berhasil disimpan ke 'models/hybrid_recommender.joblib'!")