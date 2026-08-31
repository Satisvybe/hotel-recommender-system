import numpy as np
import pandas as pd

class HybridHotelRecommender:
    def __init__(self, hotels_df, cosine_sim, predicted_ratings_df):
        self.hotels_df = hotels_df
        self.cosine_sim = cosine_sim
        self.predicted_ratings_df = predicted_ratings_df
        self.hotel_id_to_idx = {hid: idx for idx, hid in enumerate(hotels_df['hotel_id'])}
        self.idx_to_hotel_id = {idx: hid for idx, hid in enumerate(hotels_df['hotel_id'])}

    def recommend(self, user_id: int, hotel_id_seed: int, top_k: int = 5, alpha: float = 0.5):
        # A. Content-Based
        if hotel_id_seed in self.hotel_id_to_idx:
            idx = self.hotel_id_to_idx[hotel_id_seed]
            content_scores = self.cosine_sim[idx].copy()
        else:
            content_scores = np.zeros(len(self.hotels_df))

        if content_scores.max() > 0:
            content_scores = content_scores / content_scores.max()

        # B. Collaborative
        collab_scores = np.zeros(len(self.hotels_df))
        if user_id in self.predicted_ratings_df.index:
            user_preds = self.predicted_ratings_df.loc[user_id]
            for h_idx, hid in self.idx_to_hotel_id.items():
                if hid in user_preds:
                    collab_scores[h_idx] = user_preds[hid]
            
            if collab_scores.max() > 0:
                collab_scores = collab_scores / collab_scores.max()

        # C. Hybrid Merger
        if user_id not in self.predicted_ratings_df.index:
            hybrid_scores = content_scores
        else:
            hybrid_scores = (alpha * collab_scores) + ((1 - alpha) * content_scores)

        ranked_indices = np.argsort(hybrid_scores)[::-1]
        
        results = []
        for idx in ranked_indices:
            hid = self.idx_to_hotel_id[idx]
            if hid == hotel_id_seed:
                continue
            
            hotel_info = self.hotels_df[self.hotels_df['hotel_id'] == hid].iloc[0]
            results.append({
                "hotel_id": int(hid),
                "hotel_name": str(hotel_info['hotel_name']),
                "city": str(hotel_info['city']),
                "categories": str(hotel_info['categories']),
                "score": round(float(hybrid_scores[idx]), 4)
            })
            if len(results) >= top_k:
                break
                
        return results