# Smart Search / Recommendation API (Gemini Embeddings)

Lightweight API that recommends the top 3 products for a user query using embedding-based semantic similarity (Gemini embeddings) and returns brief explanations per product.

## Features
- FastAPI backend (`POST /recommend`)
- Gemini embeddings model: `gemini-embedding-001`
- Deterministic/near-deterministic: cosine similarity ranking (no generative randomness)
- Explanations for each recommendation
- Robust fallback: keyword-based scoring if Gemini API fails
- In-memory embedding cache for performance

## Tech Stack
- Python 3.11 / 3.12 (recommended)
- FastAPI + Uvicorn
- google-genai (Gemini API)
- NumPy

---

## Setup

### 1) Create venv and install dependencies
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
# source venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

Run
uvicorn app:app --reload --port 8000


Open Swagger UI:

http://127.0.0.1:8000/docs

Health check:

http://127.0.0.1:8000/health

API
POST /recommend

Returns top 3 recommendations with a short explanation per product.

Request
{
  "query": "red party dress",
  "products": [
    { "id": 1, "title": "Red Sequin Gown", "tags": ["party", "evening"] },
    { "id": 2, "title": "Black Cocktail Dress", "tags": ["cocktail"] },
    { "id": 3, "title": "Red Maxi Dress", "tags": ["casual"] }
  ]
}

Response (example)
{
  "query": "red party dress",
  "method": "embedding",
  "recommendations": [
    {
      "id": 1,
      "title": "Red Sequin Gown",
      "tags": ["party", "evening"],
      "score": 0.823114,
      "explanation": "High semantic similarity (cosine=0.823). Matched signals: red, party, evening."
    }
  ]
}


## Notes:

method is "embedding" when Gemini embeddings succeed.

If Gemini fails (quota/network/invalid key), method becomes "lexical_fallback" and the explanations indicate fallback scoring.

Robustness / Failure Handling

If external Gemini embeddings call fails, the system automatically falls back to deterministic keyword scoring (token overlaps + small intent/color boosts).

Input validation is enforced via Pydantic models.

Embeddings are cached in memory during process lifetime to reduce repeated calls.

About “Mock external systems”

Not necessary here, because:

External dependency is only Gemini embeddings

We already have fallback logic if it fails (robustness)
If they insist on a mock: tell me and I’ll add a MOCK_EMBEDDINGS=true mode that returns deterministic fake vectors (no API calls).
