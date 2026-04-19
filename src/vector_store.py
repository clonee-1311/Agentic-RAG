"""
vector_store.py — TF-IDF embedding + cosine similarity retrieval.

EMBEDDING CHOICE RATIONALE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━
We use TF-IDF (Term Frequency–Inverse Document Frequency) because:

1. Zero external dependencies — fully reproducible offline, no API keys needed.
2. These documents are domain-specific (AI regulation). TF-IDF gives HIGH weight
   to rare domain terms like "conformity assessment", "10^26 FLOPs", "GDPR",
   which are exactly the terms that discriminate good chunks from irrelevant ones.
3. For short factual Q&A (our use case), keyword overlap is often sufficient.
   Semantic embedding would help with paraphrase queries ("what fines?" vs "penalties")
   but TF-IDF + explicit keyword expansion handles this well enough.

KNOWN LIMITATION: TF-IDF fails on purely semantic queries ("what are the risks?")
where no exact keyword match exists. This is documented in FAILURES.md.

RETRIEVAL MECHANISM:
  - fit TfidfVectorizer on all chunks (vocabulary = document corpus)
  - at query time: transform query → same TF-IDF space → cosine similarity vs all chunks
  - return top-k chunks by cosine score
  - minimum score threshold (default 0.05) filters completely irrelevant chunks
"""

import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


STORE_PATH = Path(__file__).parent.parent / "output" / "vector_store.pkl"


class TFIDFVectorStore:
    """
    Wraps a TfidfVectorizer fitted on the chunk corpus.
    Supports retrieval by cosine similarity.
    """

    def __init__(
        self,
        max_features: int = 8000,
        ngram_range: Tuple[int, int] = (1, 2),  # unigrams + bigrams
    ):
        """
        max_features=8000: caps vocabulary removes very rare OCR noise
        ngram_range=(1,2): bigrams capture conformity assessment,high risk as single features
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,      # log(1+tf) dampens effect of repetitive terms
            min_df=1,               # keep even terms appearing in 1 doc (domain-specific)
            stop_words="english",
        )
        self.chunk_matrix  = None   # shape: (n_chunks, n_features)
        self.chunks: List[Dict[str, Any]] = []
        self.is_fitted = False

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        """Fit vectorizer on all chunks and store the matrix."""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.chunk_matrix = self.vectorizer.fit_transform(texts)  # sparse CSR
        self.is_fitted = True
        n_features = self.chunk_matrix.shape[1]
        print(f"  Vector store built: {len(chunks)} chunks × {n_features} features")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.05,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top_k chunks most similar to query.
        Returns list of {chunk, score} dicts, sorted descending.
        """
        if not self.is_fitted:
            raise RuntimeError("Vector store not fitted. Call build() first.")

        query_vec = self.vectorizer.transform([query])
        scores    = cosine_similarity(query_vec, self.chunk_matrix)[0]  # (n_chunks,)

        # Get indices sorted by descending score
        ranked_idx = np.argsort(scores)[::-1]

        results = []
        for idx in ranked_idx[:top_k * 3]:   # over-fetch, then filter
            score = float(scores[idx])
            if score < min_score:
                break
            results.append({
                "chunk":  self.chunks[idx],
                "score":  round(score, 4),
                "rank":   len(results) + 1,
            })
            if len(results) >= top_k:
                break

        return results

    def save(self, path: Path = STORE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer,
                         "matrix":     self.chunk_matrix,
                         "chunks":     self.chunks}, f)
        print(f"  Vector store saved: {path}")

    @classmethod
    def load(cls, path: Path = STORE_PATH) -> "TFIDFVectorStore":
        with open(path, "rb") as f:
            data = pickle.load(f)
        store = cls()
        store.vectorizer    = data["vectorizer"]
        store.chunk_matrix  = data["matrix"]
        store.chunks        = data["chunks"]
        store.is_fitted     = True
        print(f"  Vector store loaded: {len(store.chunks)} chunks")
        return store


def get_retrieval_stats(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return summary statistics for a retrieval result set."""
    if not results:
        return {"count": 0, "max_score": 0.0, "min_score": 0.0, "avg_score": 0.0}
    scores = [r["score"] for r in results]
    return {
        "count":     len(results),
        "max_score": round(max(scores), 4),
        "min_score": round(min(scores), 4),
        "avg_score": round(sum(scores) / len(scores), 4),
        "docs":      list({r["chunk"]["doc_id"] for r in results}),
    }


if __name__ == "__main__":
    from ingestion import ingest_documents, load_index, INDEX_PATH

    print("=== Building Vector Store ===")
    try:
        chunks = load_index()
    except FileNotFoundError:
        chunks = ingest_documents()

    store = TFIDFVectorStore()
    store.build(chunks)
    store.save()

    # Quick smoke test
    print("\n--- Retrieval smoke test ---")
    results = store.retrieve("What are the penalties for violating the EU AI Act?", top_k=3)
    for r in results:
        print(f"  [{r['score']:.4f}] {r['chunk']['chunk_id']}: {r['chunk']['text'][:80]}...")
