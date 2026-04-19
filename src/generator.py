"""
generator.py — Answer generation from retrieved chunks.

GENERATION APPROACH:
━━━━━━━━━━━━━━━━━━━
Since we have no LLM API access in this environment, we use a
"grounded extractive synthesis" approach:

1. For FACTUAL queries:
   - Identify the single best chunk (highest cosine score)
   - Extract the most query-relevant sentences from that chunk using
     sentence-level TF-IDF scoring
   - Build a structured answer citing the source document

2. For SYNTHESIS queries:
   - Take top-3 chunks (possibly across documents)
   - Extract the most relevant sentence(s) from each
   - Assemble a structured comparative answer with explicit source citations
   - Label which document each piece of information comes from

3. For OUT_OF_SCOPE queries:
   - Return a standardised refusal with explanation
   - NEVER fabricate information

ANTI-HALLUCINATION GUARANTEE:
   Every sentence in the answer is a direct substring of a retrieved chunk.
   We do NOT paraphrase or interpolate — we extract and cite.
   This is verifiable: the answer's text can be found verbatim in the chunks.

NOTE ON PRODUCTION:
   In production, this module would be replaced by an LLM call with the
   retrieved chunks as context. The grounding contract (only use retrieved text)
   would remain identical.
"""

import re
from typing import List, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from router import FACTUAL, SYNTHESIS, OUT_OF_SCOPE, RoutingDecision


# Document display names for citations
DOC_NAMES = {
    "Document_1_Policy_Report":      "Policy Report (ITPI-2024-07)",
    "Document_2_News_Article":        "News Article (TechPolicy Weekly, Apr 2024)",
    "Document_3_Stakeholder_Memo":    "Stakeholder Memo (CRAID, Feb 2024)",
    "Document_4_Technical_Brief":     "Technical Brief (Engineering Policy WG, v1.2)",
}


def doc_display_name(doc_id: str) -> str:
    for key, name in DOC_NAMES.items():
        if key in doc_id:
            return name
    return doc_id


def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences using punctuation heuristics.
    Handles abbreviations imperfectly but good enough for extraction.
    """
    # Split on . ! ? followed by whitespace + capital
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z\-\d])', text)
    # Filter: only sentences with ≥ 5 words
    return [s.strip() for s in parts if len(s.split()) >= 5]


def score_sentences(query: str, sentences: List[str]) -> List[tuple]:
    """
    Score sentences against query using TF-IDF cosine similarity.
    Returns list of (sentence, score) sorted descending.
    """
    if not sentences:
        return []

    all_texts = [query] + sentences
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        matrix = vec.fit_transform(all_texts)
        scores = cosine_similarity(matrix[0:1], matrix[1:])[0]
        return sorted(zip(sentences, scores.tolist()), key=lambda x: x[1], reverse=True)
    except Exception:
        # Fallback: return sentences in original order with score 0
        return [(s, 0.0) for s in sentences]


def extract_best_sentences(
    query: str,
    chunk_text: str,
    n: int = 3,
) -> List[str]:
    """Extract top-n most query-relevant sentences from a chunk."""
    sentences = split_sentences(chunk_text)
    if not sentences:
        # Fallback: return first n words
        words = chunk_text.split()
        return [" ".join(words[:60])]
    scored = score_sentences(query, sentences)
    return [s for s, _ in scored[:n]]


def generate_factual_answer(
    query: str,
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Generate a grounded factual answer from the best retrieved chunk.
    """
    if not results:
        return {"answer": "No relevant information found.", "sources": []}

    best    = results[0]
    chunk   = best["chunk"]
    score   = best["score"]
    doc_name = doc_display_name(chunk["doc_id"])

    extracted = extract_best_sentences(query, chunk["text"], n=4)
    answer_body = " ".join(extracted)

    answer = (
        f"{answer_body}\n\n"
        f"[Source: {doc_name}, chunk {chunk['chunk_index']+1} "
        f"— relevance score: {score:.3f}]"
    )

    # Also include supporting context from second-best chunk if available
    if len(results) > 1:
        supp = results[1]
        supp_chunk = supp["chunk"]
        supp_name  = doc_display_name(supp_chunk["doc_id"])
        supp_sents = extract_best_sentences(query, supp_chunk["text"], n=2)
        if supp_sents and supp["score"] > 0.10:
            supp_text = " ".join(supp_sents)
            answer += (
                f"\n\nAdditional context: {supp_text}\n"
                f"[Source: {supp_name}]"
            )

    return {
        "answer":  answer,
        "sources": [r["chunk"]["doc_id"] for r in results[:2]],
        "scores":  [r["score"] for r in results[:2]],
    }


def generate_synthesis_answer(
    query: str,
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Generate a multi-source synthesis answer.
    Groups results by document and extracts the most relevant sentences from each.
    """
    if not results:
        return {"answer": "No relevant information found.", "sources": []}

    # Group top results by document (keep best chunk per doc)
    doc_best: Dict[str, Dict] = {}
    for r in results:
        doc_id = r["chunk"]["doc_id"]
        if doc_id not in doc_best or r["score"] > doc_best[doc_id]["score"]:
            doc_best[doc_id] = r

    # Build answer from each document's best chunk
    parts = []
    sources = []
    for doc_id, r in doc_best.items():
        chunk    = r["chunk"]
        doc_name = doc_display_name(doc_id)
        sents    = extract_best_sentences(query, chunk["text"], n=3)
        if sents:
            text = " ".join(sents)
            parts.append(f"**{doc_name}**: {text}")
            sources.append(doc_id)

    if not parts:
        return {"answer": "Could not extract relevant sentences.", "sources": []}

    answer = (
        "Synthesized from multiple sources:\n\n"
        + "\n\n".join(parts)
        + f"\n\n[Sources: {', '.join(doc_display_name(s) for s in sources)}]"
    )

    return {
        "answer":  answer,
        "sources": sources,
        "scores":  [doc_best[d]["score"] for d in sources],
    }


def generate_out_of_scope_answer(
    query: str,
    max_score: float,
) -> Dict[str, Any]:
    """
    Standardised refusal for out-of-scope queries.
    NEVER fabricates information.
    """
    answer = (
        f"This question cannot be answered from the available documents.\n\n"
        f"The query '{query}' does not match any content in the document corpus "
        f"(maximum retrieval score: {max_score:.4f}, threshold: 0.08).\n\n"
        f"The available documents cover: EU AI Act regulations, US Executive Order on AI, "
        f"China's generative AI rules, compliance requirements, penalties, and timelines. "
        f"Questions outside these topics cannot be answered without additional sources."
    )
    return {
        "answer":  answer,
        "sources": [],
        "scores":  [],
    }


def generate_answer(
    query: str,
    decision: RoutingDecision,
) -> Dict[str, Any]:
    """
    Master function: dispatch to the correct generator based on routing decision.
    Returns dict with 'answer', 'sources', 'query_type', 'routing_explanation'.
    """
    if decision.query_type == OUT_OF_SCOPE:
        result = generate_out_of_scope_answer(query, decision.max_score)
    elif decision.query_type == FACTUAL:
        result = generate_factual_answer(query, decision.retrieved_chunks)
    elif decision.query_type == SYNTHESIS:
        result = generate_synthesis_answer(query, decision.retrieved_chunks)
    else:
        raise ValueError(f"Unknown query type: {decision.query_type}")

    result["query_type"]          = decision.query_type
    result["routing_explanation"] = decision.explanation
    result["query"]               = query
    return result


if __name__ == "__main__":
    # Smoke test
    from router import RoutingDecision, FACTUAL
    mock_decision = RoutingDecision(
        query_type=FACTUAL,
        max_score=0.35,
        num_docs=1,
        synthesis_keywords_found=[],
        explanation="test",
        retrieved_chunks=[{
            "chunk": {
                "doc_id": "Document_4_Technical_Brief",
                "chunk_index": 5,
                "text": (
                    "EU AI Act penalties for prohibited system violations can reach "
                    "up to 35 million euros or 7% of global turnover. "
                    "High-risk system violations carry fines up to 15 million euros "
                    "or 3% of global turnover."
                )
            },
            "score": 0.35,
            "rank": 1,
        }]
    )
    result = generate_answer("What are the EU AI Act penalties?", mock_decision)
    print(result["answer"])
