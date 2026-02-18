from typing import List, Union
from fastapi import FastAPI
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from recommender import GeminiEmbeddingRecommender

load_dotenv()
app = FastAPI(title="Smart Search / Recommendation API (Gemini Embeddings)")

class Product(BaseModel):
    id: Union[int, str]
    title: str
    tags: List[str] = Field(default_factory=list)

class RecommendRequest(BaseModel):
    query: str
    products: List[Product]

class RecommendItem(BaseModel):
    id: Union[int, str]
    title: str
    tags: List[str]
    score: float
    explanation: str

class RecommendResponse(BaseModel):
    query: str
    method: str
    recommendations: List[RecommendItem]

reco = GeminiEmbeddingRecommender()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/")
def root():
    return {"message": "API is running. Go to /docs for Swagger UI."}

@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    products = [p.model_dump() for p in req.products]
    recs, method = reco.recommend(req.query, products, top_k=3)
    return {"query": req.query, "method": method, "recommendations": recs}
