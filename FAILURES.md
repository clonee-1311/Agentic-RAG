# FAILURES.md — Failure Analysis

This document identifies and analyses every failure mode observed in the
evaluation run (9/15 routing accuracy, 3/5 OOS safety).

---

## Failure 1: FACTUAL queries routed as SYNTHESIS (F1, F3, F4, F5)

**What happened:**
4 out of 5 FACTUAL queries were misclassified as SYNTHESIS.

**Example:**
- Query: "What risk categories does the EU AI Act define?" predicted SYNTHESIS
- Correct type: FACTUAL (all four categories listed in a single chunk)

**Root cause:**
The multi-document detection rule fires whenever top results span ≥2 documents.
Because these factual queries are about well-known terms (EU AI Act, high-risk, etc.)
that appear in EVERY document, retrieval naturally returns chunks from multiple docs
even for single-doc questions. The multi-doc signal is too sensitive.

**Evidence from output:**
- F4 retrieved chunks from both `Document_4_Technical_Brief` and `Document_1_Policy_Report`
  despite the answer being fully contained in the Technical Brief alone.

**Practical impact:**
Mild — synthesis mode still returns a correct, grounded answer. The penalty is
verbosity and redundant source citations, not hallucination.

**What we would do differently:**
Option A: Raise MULTI_DOC_THRESHOLD from 2 to 3 documents.
Option B: Add a "dominant document" check: if >60% of the top-k results come from
  one doc AND no synthesis keywords are present to classify as FACTUAL regardless.
Option C: Use score gap: if the best chunk scores significantly higher than second-doc
  chunks (gap > 0.05), route as FACTUAL to that document.

Implementation sketch:
```python
# In router.py — add before multi-doc check:
top_doc = doc_ids[0]
top_doc_count = doc_ids.count(top_doc)
dominance = top_doc_count / len(doc_ids)
if dominance >= 0.6 and not keywords_found:
    return FACTUAL  # one document clearly dominates
```

---

## Failure 2: "European Union" triggers FACTUAL routing for out-of-scope query (O2, O4)

**What happened:**
- O2: "What is the GDP of the European Union in 2023?" to classified as FACTUAL
- O4: "What are the specific requirements of Canada's AI regulation law?" to classified as FACTUAL

**Root cause:**
The query "European Union" shares vocabulary with documents. "Canada" appears in
the Stakeholder Memo header (Our members operate across the US, EU, UK, and Canada).
TF-IDF gives these queries a retrieval score above the OUT_OF_SCOPE_THRESHOLD (0.08),
so they pass Stage 1 and are routed as FACTUAL.

The system then generates an answer from chunks about EU regulation when the question
asks about GDP this is a hallucination risk.

**Actual output for O2:**
This question cannot be answered was NOT generated.
Instead, chunks about EU AI Act were retrieved and an answer was produced.
This triggered the OOS Safety failure flag.

**Root cause (deeper):**
TF-IDF does not distinguish European Union as a subject from European Union mentioned
incidentally. A semantic embedding model (e.g., sentence-transformers) would place
GDP of European Union far from AI regulation in vector space.

**What we would do differently:**
Option A: Semantic embeddings use all-MiniLM-L6-v2 (sentence-transformers).
  This is the primary fix. Cosine similarity between GDP of European Union
  and any regulatory chunk would be <0.1 in semantic space vs ~0.12 in TF-IDF space.

Option B: Query intent classifier train a lightweight logistic regression on
  query type signals (question word, subject domain) to filter before retrieval.

Option C: Raise OUT_OF_SCOPE_THRESHOLD to 0.12. This would catch O2/O4 but risks
  false negatives on legitimate borderline queries.

## Failure 3: Small corpus → retrieval chunks too coarse (affects all F-type scores)

**What happened:**
Mean Keyword F1 for FACTUAL queries is only 0.081. The retrieved chunks are correct
(100% retrieval hit rate) but the extracted sentences often include surrounding noise
rather than the specific answer sentence.

**Example (F5):**
- Query: "What documentation must be maintained for high-risk AI systems?"
- Best chunk contains the answer (7 item documentation list)
- But chunk also contains 200 words of surrounding context from the same section
- Sentence extractor picks verbose sentences instead of the list items
- Result: answer misses "training data", "validation", "testing" keywords F1=0.056

**Root cause:**
With only 9 chunks total (300 words each), each chunk contains multiple topics.
The Technical Brief's Section 2 (documentation) and Section 3 (US requirements)
are merged into a single chunk because both fit within 300 words.

**What we would do differently:**
Option A: Reduce chunk size to 150 words with 40-word overlap for small corpora.
  Smaller chunks = more precise retrieval when corpus is small.

Option B: Structure-aware chunking: split on section headers (SECTION \d+: pattern)
  BEFORE applying the sliding window. This preserves logical document structure.
  Implementation:
  ```python
  sections = re.split(r'\n+SECTION \d+[:\.]', text)
  for section in sections:
      chunks += sliding_window_chunks(section.split(), 150, 30)
  ```

Option C: Sentence-level retrieval as a second stage: after finding the best chunk,
  run sentence-level cosine similarity to find the most precise answer sentence.
  We partially do this but sentence splitting struggles with bullet-point lists.

---

## Failure 4 (Minor): Penalty figure inconsistency not flagged to user

**What happened:**
S3 asked about the differences in penalty figures across documents.
The system correctly retrieved chunks from 3 documents. However, the generated answer
presents all three documents text without explicitly flagging the contradiction:
- Policy Report says: "30 million euros or 6%"
- Technical Brief says: "35 million euros or 7%"
- News Article says: "35 million euros or 7% ... supersede figures reported in our March issue"

The synthesis answer presents these as parallel sources without resolving the conflict.

**Root cause:**
The generator has no contradiction-detection logic. It treats all retrieved chunks
as equally valid sources and presents them in parallel.

**Practical impact:**
A user reading the synthesis answer would need to notice the discrepancy themselves.
The system does not hallucinate (it quotes exact figures from documents) but it also
does not help the user navigate the inconsistency.

**What we would do differently:**
Add a contradiction detector that:
1. Extracts numeric values from retrieved chunks for the same entity (e.g., penalty amounts)
2. Detects when values differ across sources
3. Adds a "[NOTE: Sources disagree — see individual citations]" flag in the answer
4. Presents the most authoritative source (e.g., final published text) first

---

## Summary Table

Failure 1: FACTUAL queries misrouted as SYNTHESIS (F1, F3, F4, F5)
This was the most widespread issue, affecting four out of five factual test questions. The severity is low because the system still returns a correct and grounded answer, just a more verbose one with unnecessary citations from multiple sources. The root cause is that the multi-document trigger fires too easily on a small corpus where common regulatory terms appear across all documents. The fix is simple: add a dominance check so that if more than 60% of top retrieved chunks come from the same document and no synthesis keywords appear in the query, the router should classify it as FACTUAL regardless of how many documents show up in results.
Failure 2: Out of scope queries slipping through as FACTUAL (O2, O4)
This is the most serious failure in the system. Queries about the GDP of the European Union and Canada's AI regulation both share surface vocabulary with the regulatory documents, so their TF-IDF scores cleared the out of scope threshold even though no relevant answers exist in the corpus. This creates a genuine hallucination risk. The core problem is that TF-IDF cannot distinguish between a term appearing as the subject of a question versus appearing incidentally in a document. Fixing this properly requires replacing TF-IDF with semantic embeddings such as sentence-transformers, which would push these unrelated queries far enough from the corpus vectors that they get correctly rejected.
Failure 3: Coarse chunks causing low answer quality on factual questions (F1 through F5)
The keyword F1 scores across all factual questions were lower than expected. The right chunks were being retrieved every time, but at 300 words per chunk, a single chunk often spans multiple document sections. The sentence extractor then pulls in surrounding context noise instead of the precise answer sentence. This is a medium severity issue since retrieval itself is working correctly. The fix requires low effort: reducing chunk size to around 150 words with proportionally smaller overlap would isolate answer sentences much more tightly and improve extraction precision.
Failure 4: Contradictory information not flagged to the user (S3)
When the system retrieved chunks from three different documents containing conflicting penalty figures, it presented all of them in parallel without alerting the user to the disagreement. The Policy Report states 30 million euros and 6% while the Technical Brief and News Article both state 35 million euros and 7%. No hallucination occurred since every figure quoted is real and sourced, but a user reading the synthesised answer would need to notice the contradiction themselves. Resolving this properly would require building a contradiction detection layer that compares numeric values for the same entity across sources and injects a warning when they disagree, which is the most complex fix of the four failures identified.

**Single highest-value fix:** Replace TF-IDF with sentence-transformers embeddings.
This would fix Failure 2 entirely and improve Failure 3 significantly.
Estimated improvement: routing accuracy 60% to ~85%, OOS safety 60% to ~95%.
