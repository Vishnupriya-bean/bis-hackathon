"""
BIS Standard Discovery RAG - FastAPI Backend
Serves the RAG pipeline via REST API and generates rationale using Gemini.

Start the server:
    uvicorn src.app:app --reload --port 8000

API Endpoints:
    POST /recommend  - Get top BIS standards for a product description
    GET  /health     - Health check
"""

import os
import re
import pickle
import time
import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load .env file if present (local dev). In production, set the env var directly.
load_dotenv()

# ─── Config ────────────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is not set. Create a .env file or set it in your shell.")
MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_DIR = "data/index"

# ─── Init ──────────────────────────────────────────────────────────────────────
_genai_client = genai.Client(api_key=GEMINI_API_KEY)

app = FastAPI(
    title="BIS Standard Discovery API",
    description="AI-powered RAG engine to find relevant BIS standards for building materials",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Load Artifacts at Startup ─────────────────────────────────────────────────
print("Loading embedding model...")
_model = SentenceTransformer(MODEL_NAME)

print("Loading FAISS index...")
_index = faiss.read_index(os.path.join(INDEX_DIR, "vector_index.faiss"))

with open(os.path.join(INDEX_DIR, "chunks.pkl"), "rb") as f:
    _chunks = pickle.load(f)

_metadata = None
metadata_path = os.path.join(INDEX_DIR, "metadata.pkl")
if os.path.exists(metadata_path):
    with open(metadata_path, "rb") as f:
        _metadata = pickle.load(f)

print(f"[Ready] {_index.ntotal} vectors loaded.")


# ─── Helpers ───────────────────────────────────────────────────────────────────
def normalize_std_id(raw: str) -> str:
    s = re.sub(r"(?i)\(part", "(Part", raw)
    s = re.sub(r"(?i)IS\s+", "IS ", s)
    s = re.sub(r"\s*:\s*", ": ", s)
    return s.strip()


def extract_standards_from_text(text: str):
    pattern = r"IS\s*\d+(?:\s*\([Pp]art\s*\d+\))?\s*:\s*\d{4}"
    return [normalize_std_id(m) for m in re.findall(pattern, text, re.IGNORECASE)]


def retrieve_standards(query: str, top_k: int = 5):
    vec = _model.encode([query], convert_to_numpy=True).astype(np.float32)
    query_words = set(re.findall(r"\w+", query.lower()))

    k = min(30, _index.ntotal)
    D, I = _index.search(vec, k)

    standard_scores = {}
    for dist, idx in zip(D[0], I[0]):
        chunk_text = _chunks[idx]
        chunk_words = set(re.findall(r"\w+", chunk_text.lower()))
        overlap = len(query_words.intersection(chunk_words))
        adjusted_score = float(dist) - (overlap * 0.08)

        if _metadata and _metadata[idx]["std_id"]:
            std_id = _metadata[idx]["std_id"]
            chunk_content = chunk_text
        else:
            stds = extract_standards_from_text(chunk_text)
            if not stds or len(stds) > 4:
                continue
            std_id = stds[0]
            chunk_content = chunk_text

        norm = std_id.replace(" ", "").lower()
        if norm not in standard_scores:
            standard_scores[norm] = {
                "std_id": std_id,
                "score": adjusted_score,
                "content": chunk_content[:800],
            }
        else:
            if adjusted_score < standard_scores[norm]["score"]:
                standard_scores[norm]["score"] = adjusted_score

    sorted_stds = sorted(standard_scores.values(), key=lambda x: x["score"])
    return sorted_stds[:top_k]


def generate_rationale(query: str, std_id: str, content: str) -> str:
    prompt = f"""You are an expert on Bureau of Indian Standards (BIS) regulations for building materials.

A user asked: "{query}"

The relevant standard is {std_id}. Here is a summary from the standard:
{content[:500]}

Write a 2-sentence rationale explaining WHY this standard is relevant to the user's query.
Be specific, factual, and mention the standard number. Do NOT make up any IS standard numbers.
Only use information from the provided summary."""
    try:
        response = _genai_client.models.generate_content(
            model="gemini-1.5-flash",
            contents=prompt
        )
        return response.text.strip()
    except Exception:
        return f"{std_id} is relevant to your query based on the product description provided."


# ─── Schemas ───────────────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    query: str
    top_k: int = 5


class StandardResult(BaseModel):
    std_id: str
    rationale: str
    relevance_score: float


class RecommendResponse(BaseModel):
    query: str
    standards: list[StandardResult]
    latency_seconds: float


# ─── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "indexed_standards": _index.ntotal}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    start = time.time()
    top_results = retrieve_standards(req.query, top_k=req.top_k)

    standards = []
    for r in top_results:
        rationale = generate_rationale(req.query, r["std_id"], r["content"])
        standards.append(
            StandardResult(
                std_id=r["std_id"],
                rationale=rationale,
                relevance_score=round(1 / (1 + r["score"]), 4),
            )
        )

    latency = round(time.time() - start, 2)
    return RecommendResponse(query=req.query, standards=standards, latency_seconds=latency)
