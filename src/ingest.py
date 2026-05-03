"""
BIS Standard Discovery RAG - Data Ingestion Script
Parses dataset.pdf (BIS SP 21) and builds a FAISS vector index.

CHUNKING STRATEGY: Section-Aware Splitting
  Instead of arbitrary word-count chunks, this script detects the
  "SUMMARY OF IS XXXX" header for each standard in the PDF and uses
  each standard's full description as a single chunk. This ensures
  each vector in the index maps directly to one IS standard,
  maximizing retrieval precision.
"""

import os
import re
import pickle
import fitz  # PyMuPDF
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"


def clean_text(text: str) -> str:
    """Remove excessive whitespace from extracted PDF text."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_std_id(raw: str) -> str:
    """
    Normalize an IS standard ID to the canonical format: 'IS 269: 1989'
    Handles: 'IS269:1989', 'IS 269 :1989', 'IS 1489 (Part 2) : 1991', etc.
    """
    s = re.sub(r"(?i)\(part", "(Part", raw)
    s = re.sub(r"(?i)IS\s+", "IS ", s)
    s = re.sub(r"\s*:\s*", ": ", s)
    s = re.sub(r"\(\s*Part\s*", "(Part ", s)
    s = re.sub(r"\s+\)", ")", s)
    return s.strip()


def extract_sections(text: str):
    """
    Split the entire PDF text into per-standard sections using
    'SUMMARY OF IS XXXX' headers as delimiters.

    Returns:
        chunks    - list of text chunks (one per IS standard)
        metadata  - list of dicts with 'std_id' and 'title' for each chunk
    """
    # Pattern that matches "SUMMARY OF IS 269 : 1989 ..." style headers
    section_pattern = re.compile(
        r"(SUMMARY\s+OF\s+IS\s*\d+(?:\s*\([Pp]art\s*\d+\))?\s*:\s*\d{4}[^\n]*)",
        re.IGNORECASE,
    )

    parts = section_pattern.split(text)

    chunks = []
    metadata = []

    i = 0
    while i < len(parts):
        part = parts[i].strip()
        if section_pattern.match(part):
            header = part
            # The content immediately follows the header
            content = parts[i + 1].strip() if (i + 1) < len(parts) else ""
            i += 2

            # Extract the IS number from the header
            std_match = re.search(
                r"IS\s*\d+(?:\s*\([Pp]art\s*\d+\))?\s*:\s*\d{4}",
                header,
                re.IGNORECASE,
            )
            if not std_match:
                continue

            std_id = normalize_std_id(std_match.group(0))
            title = re.sub(
                r"SUMMARY\s+OF\s+IS\s*\d+(?:\s*\([Pp]art\s*\d+\))?\s*:\s*\d{4}\s*",
                "",
                header,
                flags=re.IGNORECASE,
            ).strip()

            full_chunk = header + "\n" + content
            chunks.append(full_chunk)
            metadata.append({"std_id": std_id, "title": title})
        else:
            i += 1

    return chunks, metadata


def build_index(pdf_path: str, output_dir: str):
    print(f"[1/5] Reading PDF: {pdf_path}")
    doc = fitz.open(pdf_path)
    raw_text = ""
    for page in doc:
        raw_text += page.get_text("text") + "\n"
    doc.close()
    text = clean_text(raw_text)

    print("[2/5] Splitting into per-standard sections (section-aware chunking)...")
    chunks, metadata = extract_sections(text)
    print(f"       Found {len(chunks)} BIS standard sections.")

    if len(chunks) < 10:
        print("       WARNING: Very few sections detected. Falling back to word-count chunking.")
        words = text.split()
        chunk_size, overlap = 150, 30
        i = 0
        chunks, metadata = [], []
        while i < len(words):
            chunk = " ".join(words[i : i + chunk_size])
            chunks.append(chunk)
            # Try to extract any IS number from this chunk
            std_match = re.search(r"IS\s*\d+(?:\s*\([Pp]art\s*\d+\))?\s*:\s*\d{4}", chunk, re.IGNORECASE)
            std_id = normalize_std_id(std_match.group(0)) if std_match else None
            metadata.append({"std_id": std_id, "title": ""})
            i += chunk_size - overlap

    print(f"[3/5] Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"[4/5] Encoding {len(chunks)} chunks...")
    embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

    print("[5/5] Building FAISS index and saving...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype(np.float32))

    os.makedirs(output_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(output_dir, "vector_index.faiss"))

    with open(os.path.join(output_dir, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    with open(os.path.join(output_dir, "metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)

    print(f"\n[Done] Index saved to: {output_dir}")
    print(f"   Total standards indexed: {len(chunks)}")


if __name__ == "__main__":
    build_index(pdf_path="data/dataset.pdf", output_dir="data/index")
