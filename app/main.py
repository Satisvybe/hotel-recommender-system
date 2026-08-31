import sys
import os

# Menambahkan root folder agar modul 'src' terbaca
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
from src.hybrid import HybridHotelRecommender  # <--- IMPORT PENTING

app = FastAPI(
    title="Traveloka-Style Hotel Recommender API",
    description="Production-Ready Hybrid Hotel Recommendation Engine",
    version="1.0.0"
)

class RecommendationRequest(BaseModel):
    user_id: int = Field(0, example=0)
    hotel_id_seed: int = Field(0, example=0)
    top_k: Optional[int] = Field(5, example=5)
    alpha: Optional[float] = Field(0.5, ge=0.0, le=1.0, example=0.5)

class HotelRecommendation(BaseModel):
    hotel_id: int
    hotel_name: str
    city: str
    categories: str
    score: float

class RecommendationResponse(BaseModel):
    user_id: int
    hotel_id_seed: int
    total_recommendations: int
    recommendations: List[HotelRecommendation]

MODEL_PATH = "models/hybrid_recommender.joblib"

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("✅ Model Recommender berhasil dimuat ke memory API!")
else:
    model = None

@app.get("/")
def root():
    return {"status": "online", "docs_url": "/docs"}

@app.post("/recommend", response_model=RecommendationResponse)
def get_recommendations(req: RecommendationRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model belum siap.")
    
    results = model.recommend(
        user_id=req.user_id,
        hotel_id_seed=req.hotel_id_seed,
        top_k=req.top_k,
        alpha=req.alpha
    )
    
    return {
        "user_id": req.user_id,
        "hotel_id_seed": req.hotel_id_seed,
        "total_recommendations": len(results),
        "recommendations": results
    }