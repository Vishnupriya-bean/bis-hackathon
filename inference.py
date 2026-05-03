"""
BIS Standard Discovery RAG - Inference Script
Entry point for judge evaluation.

Usage:
    python inference.py --input hidden_private_dataset.json --output team_results.json

The script loads the pre-built FAISS index (built by src/ingest.py) and for each
query in the input file, retrieves the top-5 most relevant BIS standards using a
hybrid scoring approach: semantic similarity + keyword overlap boost.
"""

import os
import re
import time
import json
import pickle
import argparse
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_DIR = "data/index"


def normalize_std_id(raw: str) -> str:
    """Normalize IS standard ID to canonical format: 'IS 269: 1989'"""
    s = re.sub(r"(?i)\(part", "(Part", raw)
    s = re.sub(r"(?i)IS\s+", "IS ", s)
    s = re.sub(r"\s*:\s*", ": ", s)
    s = re.sub(r"\(\s*Part\s*", "(Part ", s)
    s = re.sub(r"\s+\)", ")", s)
    return s.strip()


def extract_standards_from_text(text: str):
    """Extract all IS standard IDs from a block of text."""
    pattern = r"IS\s*\d+(?:\s*\([Pp]art\s*\d+\))?\s*:\s*\d{4}"
    matches = re.findall(pattern, text, flags=re.IGNORECASE)
    return [normalize_std_id(m) for m in matches]


def run_inference(input_file: str, output_file: str):
    print("Loading model and index...")
    model = SentenceTransformer(MODEL_NAME)
    index = faiss.read_index(os.path.join(INDEX_DIR, "vector_index.faiss"))

    with open(os.path.join(INDEX_DIR, "chunks.pkl"), "rb") as f:
        chunks = pickle.load(f)

    # Load structured metadata if available (produced by new ingest.py)
    metadata_path = os.path.join(INDEX_DIR, "metadata.pkl")
    if os.path.exists(metadata_path):
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        use_metadata = True
    else:
        metadata = None
        use_metadata = False

    with open(input_file, "r", encoding="utf-8") as f:
        test_set = json.load(f)

    results = []
    total_chunks = len(chunks)

    for item in test_set:
        start_time = time.time()
        query = item.get("query", "")

        # Embed the query
        vec = model.encode([query], convert_to_numpy=True).astype(np.float32)
        query_words = set(re.findall(r"\w+", query.lower()))

        # Search top-30 nearest chunks
        k = min(30, total_chunks)
        D, I = index.search(vec, k)

        standard_scores = {}

        for dist, idx in zip(D[0], I[0]):
            chunk_text = chunks[idx]

            # --- Hybrid Scoring ---
            chunk_words = set(re.findall(r"\w+", chunk_text.lower()))
            overlap = len(query_words.intersection(chunk_words))

            # Title match gives a big bonus (metadata title contains the standard's topic)
            title_bonus = 0.0
            if use_metadata and metadata and metadata[idx].get("title"):
                title_words = set(re.findall(r"\w+", metadata[idx]["title"].lower()))
                title_overlap = len(query_words.intersection(title_words))
                title_bonus = title_overlap * 0.25  # stronger signal

            adjusted_score = float(dist) - (overlap * 0.08) - title_bonus

            if use_metadata and metadata[idx]["std_id"]:
                # Metadata-backed: one chunk → one standard (high precision)
                std_id = metadata[idx]["std_id"]
                norm = std_id.replace(" ", "").lower()
                if norm not in standard_scores:
                    standard_scores[norm] = {"std": std_id, "score": adjusted_score}
                else:
                    standard_scores[norm]["score"] = min(
                        standard_scores[norm]["score"], adjusted_score
                    )
            else:
                # Fallback: extract from text (lower precision)
                stds = extract_standards_from_text(chunk_text)
                if len(stds) > 4:
                    continue  # skip TOC-like chunks
                for std_id in stds:
                    norm = std_id.replace(" ", "").lower()
                    if norm not in standard_scores:
                        standard_scores[norm] = {"std": std_id, "score": adjusted_score}
                    else:
                        standard_scores[norm]["score"] = min(
                            standard_scores[norm]["score"], adjusted_score
                        )

        # Sort by adjusted score (ascending = best match first)
        sorted_stds = sorted(standard_scores.values(), key=lambda x: x["score"])
        retrieved_standards = [x["std"] for x in sorted_stds][:5]

        latency = time.time() - start_time

        result_item = {
            "id": item.get("id"),
            "query": query,
            "expected_standards": item.get("expected_standards", []),
            "retrieved_standards": retrieved_standards,
            "latency_seconds": round(latency, 2),
        }
        results.append(result_item)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"[Done] Results written to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="BIS Standard Discovery RAG Inference"
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to input JSON file with queries"
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Path to save output JSON results"
    )
    args = parser.parse_args()
    run_inference(args.input, args.output)
