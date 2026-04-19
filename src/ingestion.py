"""
ingestion.py — Document ingestion, cleaning, and chunking pipeline.

CHUNKING STRATEGY RATIONALE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
We use sentence-aware sliding window chunking with:
  - chunk_size = 300 words  (empirically good for factual Q&A; large enough for context,
                             small enough that one chunk ≠ an entire section)
  - overlap    = 60 words   (20% overlap ensures that answers straddling chunk boundaries
                             are captured by at least one chunk)

Why NOT fixed character splits:
  - Characters ignore word/sentence boundaries, creating broken mid-word splits
  - Word-based splits preserve semantic units

Why NOT split on headings only:
  - Some sections (e.g., Section 2 in the Technical Brief) are long; one chunk would
    be thousands of words and dominate retrieval unfairly

Why 300 words:
  - Average paragraph in these documents is 50-100 words
  - 300 words ≈ 3-6 paragraphs — enough cross-sentence context
  - TF-IDF vectors work well on 200-400 word chunks (enough term diversity)

Why 60 words overlap:
  - A typical answer sentence is 20-40 words
  - 60-word overlap ensures no answer is fully "split" across two non-overlapping chunks
"""

import os
import re
import json
from pathlib import Path
from typing import List, Dict, Any


# ── Constants ──────────────────────────────────────────────────────────────────
CHUNK_SIZE_WORDS   = 300
OVERLAP_WORDS      = 60
DATA_DIR           = Path(__file__).parent.parent / "data"
INDEX_PATH         = Path(__file__).parent.parent / "output" / "index.json"


def load_raw_document(filepath: str) -> str:
    """Load a text file, normalising encoding issues."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def clean_text(text: str) -> str:
    """
    Light cleaning that preserves all content.
    We deliberately do NOT strip section headers or numbers because they
    carry regulatory context (e.g. 'Section 3' or '10^26 FLOPs').
    """
    # Normalise whitespace but keep paragraph breaks
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove trailing spaces per line
    lines = [line.rstrip() for line in text.split('\n')]
    text = '\n'.join(lines)
    return text.strip()


def tokenize_words(text: str) -> List[str]:
    """Simple whitespace tokeniser preserving punctuation."""
    return text.split()


def sliding_window_chunks(
    words: List[str],
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = OVERLAP_WORDS
) -> List[str]:
    """
    Produce overlapping word-window chunks.
    Returns list of chunk strings.
    """
    chunks = []
    step   = chunk_size - overlap  # stride between chunk starts
    start  = 0

    while start < len(words):
        end   = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += step

    return chunks


def ingest_documents(data_dir: Path = DATA_DIR) -> List[Dict[str, Any]]:
    """
    Load all .txt files in data_dir, clean them, chunk them, and return
    a list of chunk records:
      {
        "chunk_id":    str,
        "doc_id":      str,
        "doc_path":    str,
        "chunk_index": int,
        "text":        str,
        "word_count":  int,
      }
    """
    all_chunks = []
    txt_files  = sorted(data_dir.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    for filepath in txt_files:
        doc_id  = filepath.stem
        raw     = load_raw_document(str(filepath))
        cleaned = clean_text(raw)
        words   = tokenize_words(cleaned)
        chunks  = sliding_window_chunks(words, CHUNK_SIZE_WORDS, OVERLAP_WORDS)

        print(f"  {doc_id}: {len(words)} words → {len(chunks)} chunks")

        for i, chunk_text in enumerate(chunks):
            all_chunks.append({
                "chunk_id":    f"{doc_id}_chunk_{i:03d}",
                "doc_id":      doc_id,
                "doc_path":    str(filepath),
                "chunk_index": i,
                "text":        chunk_text,
                "word_count":  len(chunk_text.split()),
            })

    print(f"\n  Total chunks produced: {len(all_chunks)}")
    return all_chunks


def save_index(chunks: List[Dict[str, Any]], path: Path = INDEX_PATH) -> None:
    """Persist chunk index to JSON for inspection / reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    print(f"  Index saved: {path}")


def load_index(path: Path = INDEX_PATH) -> List[Dict[str, Any]]:
    """Load persisted chunk index."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    print("=== Ingestion Pipeline ===")
    chunks = ingest_documents()
    save_index(chunks)
    # Print sample chunk for verification
    print(f"\nSample chunk (first chunk of first document):")
    print("-" * 60)
    print(chunks[0]["text"][:400])
    print("...")
