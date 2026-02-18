import os
import re
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from google import genai

def _norm(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text

def _tokens(text: str) -> List[str]:
    return _norm(text).split()

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)

def lexical_fallback_score(query: str, title: str, tags: List[str]) -> Tuple[float, Dict[str, Any]]:
    q = set(_tokens(query))
    t = set(_tokens(title))
    g = set(_tokens(" ".join(tags or [])))

    overlap_title = len(q & t)
    overlap_tags = len(q & g)

    boosts = 0.0
    colors = {"red", "black", "blue", "green", "white", "pink", "yellow", "brown", "beige"}
    intents = {"party", "evening", "cocktail", "wedding", "formal", "casual"}

    if (q & colors) and (q & t & colors):
        boosts += 0.5
    if (q & intents) and (q & (t | g) & intents):
        boosts += 0.5

    score = 1.5 * overlap_title + 1.0 * overlap_tags + boosts
    meta = {"method": "lexical_fallback", "overlap_title": overlap_title, "overlap_tags": overlap_tags, "boosts": boosts}
    return float(score), meta

def build_explanation(query: str, product: Dict[str, Any], method: str, meta: Dict[str, Any]) -> str:
    title = product.get("title", "")
    tags = product.get("tags", []) or []

    q = set(_tokens(query))
    t = set(_tokens(title))
    g = set(_tokens(" ".join(tags)))

    matched = sorted(list((q & t) | (q & g)))
    matched_str = ", ".join(matched[:6]) if matched else "semantic similarity"

    if method == "embedding":
        sim = meta.get("similarity", 0.0)
        return f"High semantic similarity to query (cosine={sim:.3f}). Matched signals: {matched_str}."
    else:
        return (
            f"Fallback keyword match (title_overlap={meta.get('overlap_title', 0)}, "
            f"tag_overlap={meta.get('overlap_tags', 0)}, boosts={meta.get('boosts', 0.0):.1f}). "
            f"Matched: {matched_str}."
        )

class GeminiEmbeddingRecommender:
    """
    Gemini Embeddings recommender.
    One batched embedding call for: [query] + [each product text]
    Fast and near-deterministic.
    """
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-embedding-001"):
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY. Put it in .env or environment variables.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.cache: Dict[str, np.ndarray] = {}

    def _extract_vec(self, emb_obj: Any) -> np.ndarray:
        if hasattr(emb_obj, "values"):
            vals = emb_obj.values
        elif isinstance(emb_obj, dict) and "values" in emb_obj:
            vals = emb_obj["values"]
        else:
            vals = emb_obj
        vec = np.array(list(vals), dtype=np.float32)
        n = np.linalg.norm(vec)
        if n != 0:
            vec = vec / n
        return vec

    def _embed_many(self, texts: List[str]) -> List[np.ndarray]:
        out: List[Optional[np.ndarray]] = [None] * len(texts)
        to_fetch_idx = []
        to_fetch_texts = []

        for i, t in enumerate(texts):
            key = _norm(t)
            if key in self.cache:
                out[i] = self.cache[key]
            else:
                to_fetch_idx.append(i)
                to_fetch_texts.append(t)

        if to_fetch_texts:
            result = self.client.models.embed_content(
                model=self.model,
                contents=to_fetch_texts
            )
            embeddings = result.embeddings
            for j, emb in enumerate(embeddings):
                vec = self._extract_vec(emb)
                original_i = to_fetch_idx[j]
                out[original_i] = vec
                self.cache[_norm(texts[original_i])] = vec

        return [v for v in out if v is not None]

    def recommend(self, query: str, products: List[Dict[str, Any]], top_k: int = 3) -> Tuple[List[Dict[str, Any]], str]:
        if not products:
            return [], "no_products"

        product_texts = [
            f"{p.get('title','')} | tags: {', '.join(p.get('tags', []) or [])}"
            for p in products
        ]

        try:
            vecs = self._embed_many([query] + product_texts)
            qv = vecs[0]
            pvs = vecs[1:]

            scored = []
            for p, pv in zip(products, pvs):
                sim = cosine_sim(qv, pv)
                scored.append((sim, p))

            scored.sort(key=lambda x: x[0], reverse=True)
            picked = scored[: min(top_k, len(scored))]

            results = []
            for sim, p in picked:
                results.append({
                    "id": p.get("id"),
                    "title": p.get("title"),
                    "tags": p.get("tags", []) or [],
                    "score": round(float(sim), 6),
                    "explanation": build_explanation(query, p, "embedding", {"similarity": sim})
                })
            return results, "embedding"

        except Exception:
            scored = []
            for p in products:
                s, meta = lexical_fallback_score(query, p.get("title", ""), p.get("tags", []) or [])
                scored.append((s, p, meta))

            scored.sort(key=lambda x: x[0], reverse=True)
            picked = scored[: min(top_k, len(scored))]

            results = []
            for s, p, meta in picked:
                results.append({
                    "id": p.get("id"),
                    "title": p.get("title"),
                    "tags": p.get("tags", []) or [],
                    "score": round(float(s), 6),
                    "explanation": build_explanation(query, p, "lexical_fallback", meta)
                })
            return results, "lexical_fallback"
