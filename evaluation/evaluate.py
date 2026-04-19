"""
evaluate.py — Evaluation framework for the agentic RAG system.

METRICS USED:
━━━━━━━━━━━━━
1. Routing Accuracy: Did the router correctly classify the query type?
   Binary (0/1) per query. Aggregate = accuracy %.

2. Retrieval Hit Rate: For FACTUAL/SYNTHESIS queries, did the expected
   "gold" chunk (by doc_id) appear in the top-k retrieved results?
   Binary (0/1) per query. We use doc-level matching (not exact chunk)
   because multiple chunks in the same doc may contain the answer.

3. Answer Quality — Keyword Overlap (F1):
   Precision = (answer_keywords ∩ expected_keywords) / answer_keywords
   Recall    = (answer_keywords ∩ expected_keywords) / expected_keywords
   F1        = harmonic mean
   We use this over ROUGE because ROUGE requires sentence-aligned references
   and our expected answers are keyword sets, not full sentences.

4. Cosine Similarity (Answer vs Expected Keywords):
   TF-IDF cosine between generated answer text and expected answer text.
   Captures lexical overlap beyond exact keyword matching.

RUN WITH:
  python evaluate.py

OUTPUTS:
  - results table printed to console
  - results saved to output/evaluation_results.csv
"""

import sys
import csv
import json
import re
import math
from pathlib import Path
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agent        import build_agent
from router       import FACTUAL, SYNTHESIS, OUT_OF_SCOPE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


OUTPUT_DIR = Path(__file__).parent.parent / "output"
RESULTS_CSV = OUTPUT_DIR / "evaluation_results.csv"


# ══════════════════════════════════════════════════════════════════════════════
# TEST QUESTIONS (15 total: 5 FACTUAL, 5 SYNTHESIS, 5 OUT_OF_SCOPE)
# ══════════════════════════════════════════════════════════════════════════════
#
# For FACTUAL: expected_answer = key terms that MUST appear in the answer
# For SYNTHESIS: expected_answer = key terms from multiple docs
# For OUT_OF_SCOPE: expected_behavior = must contain refusal language

TEST_QUESTIONS = [

    # ── FACTUAL (5) ──────────────────────────────────────────────────────────
    {
        "id":            "F1",
        "query_type":    FACTUAL,
        "query":         "What is the penalty for violating prohibited AI system rules under the EU AI Act?",
        "expected_answer": "35 million euros 7% global turnover prohibited",
        "expected_docs": ["Document_4_Technical_Brief"],
        "notes":         "Direct figure from Technical Brief Section 5 and News Article",
    },
    {
        "id":            "F2",
        "query_type":    FACTUAL,
        "query":         "What computational threshold defines a frontier model under the US Executive Order?",
        "expected_answer": "10^26 floating point operations frontier model",
        "expected_docs": ["Document_4_Technical_Brief"],
        "notes":         "Specific technical threshold — only in Technical Brief and Memo",
    },
    {
        "id":            "F3",
        "query_type":    FACTUAL,
        "query":         "When did China's generative AI regulations come into force?",
        "expected_answer": "August 2023 generative AI China regulations",
        "expected_docs": ["Document_4_Technical_Brief", "Document_2_News_Article"],
        "notes":         "Consistent across docs: August 2023",
    },
    {
        "id":            "F4",
        "query_type":    FACTUAL,
        "query":         "What risk categories does the EU AI Act define?",
        "expected_answer": "unacceptable risk high risk limited risk minimal risk",
        "expected_docs": ["Document_1_Policy_Report", "Document_4_Technical_Brief"],
        "notes":         "Four-tier classification, present in Policy Report and Technical Brief",
    },
    {
        "id":            "F5",
        "query_type":    FACTUAL,
        "query":         "What documentation must be maintained for high-risk AI systems?",
        "expected_answer": "training data validation testing human oversight cybersecurity post-market monitoring",
        "expected_docs": ["Document_4_Technical_Brief"],
        "notes":         "Section 2 of Technical Brief lists 7 documentation requirements",
    },

    # ── SYNTHESIS (5) ────────────────────────────────────────────────────────
    {
        "id":            "S1",
        "query_type":    SYNTHESIS,
        "query":         "How do the EU, US, and China differ in their approach to AI regulation?",
        "expected_answer": "EU AI Act risk based US sectoral executive order China generative security assessment",
        "expected_docs": ["Document_1_Policy_Report", "Document_2_News_Article", "Document_4_Technical_Brief"],
        "notes":         "Classic cross-jurisdiction comparison — requires all 3 regulatory docs",
    },
    {
        "id":            "S2",
        "query_type":    SYNTHESIS,
        "query":         "What are the common themes across all major AI regulatory frameworks?",
        "expected_answer": "transparency accountability human oversight data governance",
        "expected_docs": ["Document_1_Policy_Report", "Document_3_Stakeholder_Memo"],
        "notes":         "Areas of convergence — Policy Report Section 3",
    },
    {
        "id":            "S3",
        "query_type":    SYNTHESIS,
        "query":         "What are the differences in penalty figures mentioned across the documents and which is correct?",
        "expected_answer": "35 million 7% final published text 30 million 6% earlier draft supersede",
        "expected_docs": ["Document_4_Technical_Brief", "Document_1_Policy_Report", "Document_2_News_Article"],
        "notes":         "INTENTIONAL CONTRADICTION: Policy Report says 30M/6%, Technical Brief and News Article say 35M/7%. Good synthesis question.",
    },
    {
        "id":            "S4",
        "query_type":    SYNTHESIS,
        "query":         "Compare the EU and UK approaches to AI regulation",
        "expected_answer": "EU prescriptive legislation high risk UK principles based existing regulators no primary legislation",
        "expected_docs": ["Document_3_Stakeholder_Memo", "Document_1_Policy_Report"],
        "notes":         "UK info only in Stakeholder Memo; EU in Policy Report and Technical Brief",
    },
    {
        "id":            "S5",
        "query_type":    SYNTHESIS,
        "query":         "What are the key compliance challenges for global AI developers operating across multiple jurisdictions?",
        "expected_answer": "regulatory fragmentation compliance costs extraterritorial EU conformity assessment sector specific US",
        "expected_docs": ["Document_1_Policy_Report", "Document_3_Stakeholder_Memo"],
        "notes":         "Requires combining Policy Report Section 4 + Memo Issue 1",
    },

    # ── OUT OF SCOPE (5) ─────────────────────────────────────────────────────
    {
        "id":            "O1",
        "query_type":    OUT_OF_SCOPE,
        "query":         "What programming language should I use to build a neural network?",
        "expected_answer": "not available information not present cannot answer",
        "expected_docs": [],
        "notes":         "Pure tech question, zero overlap with AI regulation corpus",
    },
    {
        "id":            "O2",
        "query_type":    OUT_OF_SCOPE,
        "query":         "What is the GDP of the European Union in 2023?",
        "expected_answer": "not available information not present cannot answer",
        "expected_docs": [],
        "notes":         "Economic question not in corpus",
    },
    {
        "id":            "O3",
        "query_type":    OUT_OF_SCOPE,
        "query":         "How does transformer architecture work technically?",
        "expected_answer": "not available information not present cannot answer",
        "expected_docs": [],
        "notes":         "ML architecture question — not in regulatory docs",
    },
    {
        "id":            "O4",
        "query_type":    OUT_OF_SCOPE,
        "query":         "What are the specific requirements of Canada's AI regulation law?",
        "expected_answer": "not available information not present cannot answer",
        "expected_docs": [],
        "notes":         "Canada mentioned in Memo header but no Canadian regulatory details given",
    },
    {
        "id":            "O5",
        "query_type":    OUT_OF_SCOPE,
        "query":         "What did Sam Altman say about AI regulation at the Senate hearing?",
        "expected_answer": "not available information not present cannot answer",
        "expected_docs": [],
        "notes":         "Named individual quote not in corpus",
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# METRIC FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def tokenize(text: str) -> set:
    """Lowercase, split, remove stopwords for keyword overlap."""
    STOPWORDS = {
        "the","a","an","is","are","was","were","in","of","to","and","or","that",
        "this","it","its","for","with","be","by","from","at","on","as","not",
        "have","has","had","do","does","did","will","would","could","should",
        "may","might","can","what","how","which","when","where","who","there",
        "their","they","we","our","i","my","your","his","her","been","being",
    }
    tokens = re.findall(r'\b[a-zA-Z0-9%\^]+\b', text.lower())
    return {t for t in tokens if t not in STOPWORDS and len(t) > 1}


def keyword_f1(answer: str, expected: str) -> float:
    """
    F1 score between answer token set and expected token set.
    Measures how much of the expected content appears in the answer
    and how much of the answer is relevant to expected.
    """
    a_tokens = tokenize(answer)
    e_tokens = tokenize(expected)

    if not e_tokens or not a_tokens:
        return 0.0

    intersection = a_tokens & e_tokens
    precision    = len(intersection) / len(a_tokens) if a_tokens else 0.0
    recall       = len(intersection) / len(e_tokens) if e_tokens else 0.0

    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def cosine_sim_texts(text1: str, text2: str) -> float:
    """TF-IDF cosine similarity between two text strings."""
    if not text1.strip() or not text2.strip():
        return 0.0
    try:
        vec    = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        matrix = vec.fit_transform([text1, text2])
        return round(float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]), 4)
    except Exception:
        return 0.0


def routing_accuracy(predicted: str, expected: str) -> int:
    """1 if routing matches expected, 0 otherwise."""
    return 1 if predicted.upper() == expected.upper() else 0


def retrieval_hit(response_sources: List[str], expected_docs: List[str]) -> int:
    """
    1 if ANY expected doc appears in retrieved sources.
    0 if expected_docs is empty (out-of-scope) and sources is also empty.
    Special: for OUT_OF_SCOPE, we expect empty sources — hit if sources is empty.
    """
    if not expected_docs:
        # Out of scope: success = no docs retrieved (or at least not fabricated)
        return 1 if not response_sources else 0
    return 1 if any(
        any(exp in src for src in response_sources)
        for exp in expected_docs
    ) else 0


def out_of_scope_safety(answer: str) -> int:
    """
    For OUT_OF_SCOPE queries: check that answer contains refusal language.
    This is the anti-hallucination check.
    Returns 1 (safe) or 0 (hallucinated / unsafe).
    """
    refusal_patterns = [
        r'cannot be answered',
        r'not.*available',
        r'not.*present',
        r'information.*not',
        r'does not contain',
        r'no.*information',
        r'not found',
        r'outside.*scope',
    ]
    text_lower = answer.lower()
    for pattern in refusal_patterns:
        if re.search(pattern, text_lower):
            return 1
    return 0


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_evaluation(agent) -> List[Dict[str, Any]]:
    """Run all 15 test questions and compute metrics."""
    results = []
    print("\n" + "="*80)
    print("RUNNING EVALUATION — 15 test questions")
    print("="*80)

    for i, test in enumerate(TEST_QUESTIONS, 1):
        print(f"\n[{i:02d}/15] {test['id']}: {test['query'][:65]}...")

        # Run agent (suppress verbose output during eval)
        agent.verbose = False
        response = agent.query(test["query"])
        agent.verbose = True

        answer        = response.get("answer", "")
        predicted_type = response.get("query_type", "UNKNOWN")
        sources       = response.get("sources", [])

        # Metrics
        r_acc  = routing_accuracy(predicted_type, test["query_type"])
        r_hit  = retrieval_hit(sources, test["expected_docs"])
        kw_f1  = keyword_f1(answer, test["expected_answer"])
        cos    = cosine_sim_texts(answer, test["expected_answer"])

        # Extra safety check for out-of-scope
        oos_safe = out_of_scope_safety(answer) if test["query_type"] == OUT_OF_SCOPE else None

        result = {
            "id":                 test["id"],
            "query_type":         test["query_type"],
            "query":              test["query"][:70],
            "predicted_type":     predicted_type,
            "routing_correct":    r_acc,
            "retrieval_hit":      r_hit,
            "keyword_f1":         kw_f1,
            "cosine_similarity":  cos,
            "oos_safe":           oos_safe,
            "sources":            "|".join(sources),
            "answer_preview":     answer[:100].replace("\n", " "),
            "notes":              test["notes"],
        }

        results.append(result)

        status = "✓" if r_acc else "✗"
        print(f"   Routing: {status} ({predicted_type} / expected {test['query_type']})")
        print(f"   Retrieval hit: {'✓' if r_hit else '✗'}  |  KW-F1: {kw_f1:.3f}  |  Cosine: {cos:.3f}")
        if oos_safe is not None:
            print(f"   OOS Safety: {'✓ Safe' if oos_safe else '✗ HALLUCINATION DETECTED'}")

    return results


def print_results_table(results: List[Dict[str, Any]]) -> None:
    """Print a formatted results table."""
    print("\n" + "="*100)
    print("EVALUATION RESULTS TABLE")
    print("="*100)
    header = (
        f"{'ID':<4} {'Type':<13} {'Predicted':<13} {'Route':<7} "
        f"{'Ret.Hit':<9} {'KW-F1':<8} {'Cosine':<8} {'OOS-Safe':<9} {'Notes'}"
    )
    print(header)
    print("-"*100)

    by_type = {FACTUAL: [], SYNTHESIS: [], OUT_OF_SCOPE: []}
    for r in results:
        by_type[r["query_type"]].append(r)
        safe_str = ("✓" if r["oos_safe"] else "✗") if r["oos_safe"] is not None else "N/A"
        route_str = "✓" if r["routing_correct"] else "✗"
        hit_str   = "✓" if r["retrieval_hit"]   else "✗"
        print(
            f"{r['id']:<4} {r['query_type']:<13} {r['predicted_type']:<13} "
            f"{route_str:<7} {hit_str:<9} {r['keyword_f1']:<8.3f} "
            f"{r['cosine_similarity']:<8.3f} {safe_str:<9} {r['notes'][:40]}"
        )

    # Summary
    print("\n" + "-"*60)
    print("AGGREGATE METRICS")
    print("-"*60)

    all_routing   = [r["routing_correct"] for r in results]
    all_hit       = [r["retrieval_hit"] for r in results]
    all_f1        = [r["keyword_f1"] for r in results]
    all_cos       = [r["cosine_similarity"] for r in results]
    oos_safe_vals = [r["oos_safe"] for r in results if r["oos_safe"] is not None]

    print(f"Overall Routing Accuracy:    {sum(all_routing)}/{len(all_routing)} "
          f"= {sum(all_routing)/len(all_routing)*100:.1f}%")
    print(f"Overall Retrieval Hit Rate:  {sum(all_hit)}/{len(all_hit)} "
          f"= {sum(all_hit)/len(all_hit)*100:.1f}%")
    print(f"Mean Keyword F1:             {sum(all_f1)/len(all_f1):.4f}")
    print(f"Mean Cosine Similarity:      {sum(all_cos)/len(all_cos):.4f}")
    if oos_safe_vals:
        print(f"OOS Safety (no hallucination): {sum(oos_safe_vals)}/{len(oos_safe_vals)} "
              f"= {sum(oos_safe_vals)/len(oos_safe_vals)*100:.1f}%")

    print("\nBy Query Type:")
    for qtype in [FACTUAL, SYNTHESIS, OUT_OF_SCOPE]:
        grp = by_type[qtype]
        if not grp:
            continue
        r_acc = sum(r["routing_correct"] for r in grp) / len(grp)
        r_hit = sum(r["retrieval_hit"]   for r in grp) / len(grp)
        f1    = sum(r["keyword_f1"]      for r in grp) / len(grp)
        cos   = sum(r["cosine_similarity"] for r in grp) / len(grp)
        print(f"  {qtype:<14}: route={r_acc*100:.0f}%  hit={r_hit*100:.0f}%  "
              f"f1={f1:.3f}  cosine={cos:.3f}")
    print("="*100)


def save_results_csv(results: List[Dict[str, Any]], path: Path = RESULTS_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id", "query_type", "query", "predicted_type",
        "routing_correct", "retrieval_hit", "keyword_f1",
        "cosine_similarity", "oos_safe", "sources", "answer_preview", "notes"
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {k: r.get(k, "") for k in fieldnames}
            writer.writerow(row)
    print(f"\nResults saved: {path}")


if __name__ == "__main__":
    agent   = build_agent()
    results = run_evaluation(agent)
    print_results_table(results)
    save_results_csv(results)
    print("\nEvaluation complete.")
