# 🏨 Traveloka-Style Hybrid Hotel Recommendation Engine

An end-to-end Machine Learning & AI Engineering project that delivers personalized hotel recommendations using a **Hybrid Approach (Content-Based + Collaborative Filtering)**. The system is served via a high-performance **FastAPI** REST API and containerized using **Docker**.

---

## 📌 Architecture & Methodology

The engine tackles the classic recommendation challenges such as the **Cold Start Problem** and **Sparsity** by fusing two distinct paradigms:
code
Code
+-----------------------------+
                  |   User Query (Seed Hotel)   |
                  +--------------+--------------+
                                 |
         +-----------------------+-----------------------+
         |                                               |
         v                                               v
+--------------------------+ +---------------------------+
| Content-Based Engine | | Collaborative Engine |
| (TF-IDF + Cosine Sim) | | (Matrix Factorization/SVD)|
+------------+-------------+ +-------------+-------------+
| |
| Normalized Content Score | Normalized Collab Score
+-----------------------+-----------------------+
|
v
+--------------------------+
| Hybrid Linear Blender |
| Score = α(Collab)+(1-α)CB|
+------------+-------------+
|
v
+--------------------------+
| Ranked Recommendations |
+--------------------------+
code
Code
1. **Content-Based Filtering:**
   * Utilizes hotel metadata (`name`, `city`, `categories/amenities`).
   * Extracts text features using **TF-IDF Vectorization** and computes **Cosine Similarity**.
2. **Collaborative Filtering:**
   * Leverages historical user ratings.
   * Employs **TruncatedSVD (Matrix Factorization)** to capture latent factors representing user preferences and hotel characteristics.
3. **Hybrid Fusion & Fallback:**
   * Dynamic linear weighting $\text{Score} = (\alpha \times S_{\text{collab}}) + ((1 - \alpha) \times S_{\text{content}})$.
   * Seamlessly falls back to Content-Based scoring for new users (*Cold Start Mitigation*).

---

## 🛠️ Tech Stack

* **Language:** Python 3.10+
* **Data & Modeling:** Pandas, NumPy, Scikit-Learn, Joblib
* **API Framework:** FastAPI, Uvicorn, Pydantic
* **DevOps / Deployment:** Docker

---

## 🚀 Getting Started

### 1. Local Setup
Clone this repository and install dependencies:
```bash
git clone https://github.com/your-username/hotel-recommender-system.git
cd hotel-recommender-system
pip install -r requirements.txt
2. Preprocess & Train the Model
code
Bash
# 1. Clean raw data
python preprocess.py

# 2. Train and serialize the hybrid model
python src/train.py
3. Run API Locally
code
Bash
uvicorn app.main:app --reload
Access the interactive Swagger UI documentation at: http://127.0.0.1:8000/docs
🐳 Docker Deployment
To build and run the service within an isolated container:
code
Bash
# 1. Build Docker Image
docker build -t hotel-recommender-api .

# 2. Run Container
docker run -d -p 8000:8000 --name recommender-app hotel-recommender-api
📡 API Endpoint Sample
POST /recommend
Request Payload:
code
JSON
{
  "user_id": 0,
  "hotel_id_seed": 0,
  "top_k": 3,
  "alpha": 0.5
}
Response (200 OK):
code
JSON
{
  "user_id": 0,
  "hotel_id_seed": 0,
  "total_recommendations": 3,
  "recommendations": [
    {
      "hotel_id": 498,
      "hotel_name": "Best Western Springfield",
      "city": "Springfield",
      "categories": "Hotels,Hotel",
      "score": 0.5079
    },
    {
      "hotel_id": 27,
      "hotel_name": "The Westin Las Vegas Hotel & Spa",
      "city": "Las Vegas",
      "categories": "Hotels,Hotel",
      "score": 0.4382
    },
    {
      "hotel_id": 195,
      "hotel_name": "Hyatt Regency-Valencia",
      "city": "Valencia",
      "categories": "Hotels,Hotels and motels,Hotel and motel reservations,Hotel",
      "score": 0.3829
    }
  ]
}