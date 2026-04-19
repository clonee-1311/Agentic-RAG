"""
router.py — Explicit, inspectable query routing logic.

ROUTING APPROACH:
━━━━━━━━━━━━━━━━
The task explicitly forbids "let the LLM decide." Our router uses a
two-stage deterministic pipeline:

STAGE 1 — RETRIEVAL SIGNAL (score-based):
  Retrieve top-5 chunks. Examine the cosine scores.
  If max_score < OUT_OF_SCOPE_THRESHOLD → classify as OUT_OF_SCOPE.
  Rationale: if no chunk is meaningfully similar to the query, the corpus
  does not contain the answer. This is a measurable, inspectable criterion.

STAGE 2 — SYNTHESIS DETECTION (keyword + multi-doc signal):
  If retrieval passes threshold, check:
    a) Does the query contain explicit comparison/aggregation keywords?
       ("compare", "difference", "across", "all", "both", "contrast",
        "how do ... differ", "what are the similarities", etc.)
    b) Do the top retrieved chunks come from ≥ 2 different documents?
  If EITHER condition is true → SYNTHESIS
  Otherwise → FACTUAL

WHY THIS IS BETTER THAN A CLASSIFIER:
  - Fully deterministic: same query always gives same routing decision
  - Inspectable: we can print WHY a routing decision was made
  - No model dependency: works with zero API calls
  - Tunable: thresholds are named constants, not magic numbers

THRESHOLDS (justified):
  OUT_OF_SCOPE_THRESHOLD = 0.08
    → TF-IDF cosine scores below 0.08 indicate essentially no keyword overlap.
      Scores this low appear when the query contains zero corpus vocabulary.
  SYNTHESIS_MIN_SCORE = 0.10
    → Must exceed this to be considered SYNTHESIS (avoids routing weak matches
      to synthesis which would produce hallucinated comparisons)
  MULTI_DOC_THRESHOLD = 2
    → If top chunks span ≥ 2 documents, the answer likely needs cross-doc synthesis.
"""

import re
from typing import List, Dict, Any, Tuple


# ── Thresholds (inspectable constants) ────────────────────────────────────────
OUT_OF_SCOPE_THRESHOLD  = 0.08   # max score below this → out of scope
SYNTHESIS_MIN_SCORE     = 0.10   # must exceed this for synthesis classification
MULTI_DOC_THRESHOLD     = 2      # distinct docs in top results to trigger synthesis
TOP_K_FOR_ROUTING       = 5      # how many chunks to retrieve for routing decision


# ── Synthesis signal keywords ──────────────────────────────────────────────────
# These n-grams explicitly signal a comparison / aggregation query
SYNTHESIS_PATTERNS = [
    r'\bcompar\w*\b',           # compare, comparing, comparison
    r'\bdifferen\w*\b',         # difference, different, differ
    r'\bsimilarit\w*\b',
    r'\bcontrast\w*\b',
    r'\bacross\s+(all\s+)?(document|jurisdiction|regulation|framework|countr)',
    r'\bsummariz\w*\b',
    r'\boverall\b',
    r'\bboth\s+the\b',
    r'\ball\s+(three|four|the)\b',
    r'\bmultiple\s+(jurisdiction|document|framework)',
    r'\bcommon\s+theme',
    r'\baggregat\w*\b',
    r'\bcombine\w*\b',
    r'\bhow\s+do\b.{0,40}\bdiffer\b',
    r'\bwhat\s+are\s+the\s+(main|key|major)?\s*(difference|similar|common)',
]

COMPILED_SYNTHESIS = [re.compile(p, re.IGNORECASE) for p in SYNTHESIS_PATTERNS]


# ── Query types ────────────────────────────────────────────────────────────────
FACTUAL      = "FACTUAL"
SYNTHESIS    = "SYNTHESIS"
OUT_OF_SCOPE = "OUT_OF_SCOPE"


class RoutingDecision:
    """Immutable record of a routing decision with full explanation."""

    def __init__(
        self,
        query_type: str,
        max_score: float,
        num_docs: int,
        synthesis_keywords_found: List[str],
        explanation: str,
        retrieved_chunks: List[Dict[str, Any]],
    ):
        self.query_type               = query_type
        self.max_score                = max_score
        self.num_docs                 = num_docs
        self.synthesis_keywords_found = synthesis_keywords_found
        self.explanation              = explanation
        self.retrieved_chunks         = retrieved_chunks

    def __repr__(self) -> str:
        return (
            f"RoutingDecision(type={self.query_type}, "
            f"max_score={self.max_score:.4f}, "
            f"num_docs={self.num_docs}, "
            f"keywords={self.synthesis_keywords_found})"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_type":               self.query_type,
            "max_score":                self.max_score,
            "num_docs_in_results":      self.num_docs,
            "synthesis_keywords_found": self.synthesis_keywords_found,
            "explanation":              self.explanation,
        }


def detect_synthesis_keywords(query: str) -> List[str]:
    """Return list of synthesis patterns that matched."""
    matched = []
    for pattern in COMPILED_SYNTHESIS:
        m = pattern.search(query)
        if m:
            matched.append(m.group(0).strip().lower())
    return matched


def route_query(
    query: str,
    retrieval_results: List[Dict[str, Any]],
) -> RoutingDecision:
    """
    Route a query given its retrieval results.

    Args:
        query:             The user's question.
        retrieval_results: Output of vector_store.retrieve() — list of {chunk, score}.

    Returns:
        RoutingDecision with explicit explanation.
    """
    # ── Stage 1: Score-based out-of-scope detection ───────────────────────────
    if not retrieval_results:
        return RoutingDecision(
            query_type=OUT_OF_SCOPE,
            max_score=0.0,
            num_docs=0,
            synthesis_keywords_found=[],
            explanation="No chunks retrieved — corpus returned no results.",
            retrieved_chunks=[],
        )

    max_score = max(r["score"] for r in retrieval_results)
    doc_ids   = [r["chunk"]["doc_id"] for r in retrieval_results]
    num_docs  = len(set(doc_ids))

    if max_score < OUT_OF_SCOPE_THRESHOLD:
        return RoutingDecision(
            query_type=OUT_OF_SCOPE,
            max_score=max_score,
            num_docs=num_docs,
            synthesis_keywords_found=[],
            explanation=(
                f"Maximum retrieval score {max_score:.4f} is below threshold "
                f"{OUT_OF_SCOPE_THRESHOLD}. No chunk has sufficient keyword "
                f"overlap with the query — information not present in corpus."
            ),
            retrieved_chunks=retrieval_results,
        )

    # ── Stage 2: Synthesis vs factual ────────────────────────────────────────
    keywords_found = detect_synthesis_keywords(query)
    multi_doc      = num_docs >= MULTI_DOC_THRESHOLD and max_score >= SYNTHESIS_MIN_SCORE

    if keywords_found or multi_doc:
        reason_parts = []
        if keywords_found:
            reason_parts.append(
                f"synthesis keywords detected: {keywords_found}"
            )
        if multi_doc:
            reason_parts.append(
                f"top results span {num_docs} different documents "
                f"(threshold: {MULTI_DOC_THRESHOLD})"
            )
        return RoutingDecision(
            query_type=SYNTHESIS,
            max_score=max_score,
            num_docs=num_docs,
            synthesis_keywords_found=keywords_found,
            explanation="Classified as SYNTHESIS because: " + "; ".join(reason_parts),
            retrieved_chunks=retrieval_results,
        )

    # Default: factual
    return RoutingDecision(
        query_type=FACTUAL,
        max_score=max_score,
        num_docs=num_docs,
        synthesis_keywords_found=[],
        explanation=(
            f"Classified as FACTUAL: max score {max_score:.4f} exceeds threshold, "
            f"no synthesis keywords detected, results concentrated in {num_docs} doc(s)."
        ),
        retrieved_chunks=retrieval_results,
    )


if __name__ == "__main__":
    # Demo routing decisions with mock scores
    test_cases = [
        ("What are the penalties for violating the EU AI Act?",
         [{"score": 0.35, "chunk": {"doc_id": "doc1", "text": "penalties..."}}]),
        ("Compare how the EU, US, and China regulate AI",
         [{"score": 0.28, "chunk": {"doc_id": "doc1", "text": "EU..."}},
          {"score": 0.25, "chunk": {"doc_id": "doc2", "text": "US..."}},
          {"score": 0.22, "chunk": {"doc_id": "doc3", "text": "China..."}}]),
        ("What is the capital of France?",
         [{"score": 0.01, "chunk": {"doc_id": "doc1", "text": "..."}}]),
    ]
    for query, mock_results in test_cases:
        decision = route_query(query, mock_results)
        print(f"\nQ: {query}")
        print(f"   → {decision.query_type}: {decision.explanation}")
