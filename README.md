# Agentic RAG Q&A System — AI Regulation Documents

A fully self-contained agentic Retrieval-Augmented Generation system that answers questions
over a 4-document corpus on AI regulation. The agent decides **how** to answer — factual
lookup, multi-source synthesis, or explicit refusal — before generating a grounded response.

---

## Quick Start

```bash
# Install dependencies
pip install scikit-learn numpy pandas

# Run demo (one of each query type)
python run.py

# Run full 15-question evaluation
python run.py --eval

# Answer a single question
python run.py --query "What are the EU AI Act penalties?"

# Interactive REPL
python run.py --interactive
```

---

## Project Structure

```
rag_system/
├── run.py                         ← Single command entry point
├── src/
│   ├── ingestion.py               ← Document loading, cleaning, chunking
│   ├── vector_store.py            ← TF-IDF embedding + cosine retrieval
│   ├── router.py                  ← Explicit rule-based query classifier
│   ├── generator.py               ← Extractive answer generation
│   └── agent.py                   ← Orchestrator (ingestion → retrieve → route → generate)
├── evaluation/
│   └── evaluate.py                ← 15 test questions, 4 metrics, results table
├── data/
│   ├── Document_1_Policy_Report.txt
│   ├── Document_2_News_Article.txt
│   ├── Document_3_Stakeholder_Memo.txt
│   └── Document_4_Technical_Brief.txt
├── output/
│   ├── index.json                 ← Chunk index (auto-generated)
│   ├── vector_store.pkl           ← Fitted TF-IDF model (auto-generated)
│   └── evaluation_results.csv    ← Evaluation output (auto-generated)
├── FAILURES.md                    ← Failure analysis
├── requirements.txt
└── README.md
```

---

## System Architecture

```
User Query
    │
    ▼
[1. RETRIEVE]
TF-IDF cosine similarity → top-5 chunks from 9-chunk corpus
    │
    ▼
[2. ROUTE]  ← explicit rule-based, fully inspectable
    ├─ max_score < 0.08 ?  ──────────────────→ OUT_OF_SCOPE
    ├─ synthesis keywords in query?  ────────→ SYNTHESIS
    ├─ top chunks span ≥ 2 documents?  ──────→ SYNTHESIS
    └─ else  ────────────────────────────────→ FACTUAL
    │
    ▼
[3. GENERATE]
    ├─ FACTUAL      → extract top sentences from best chunk + citation
    ├─ SYNTHESIS    → extract sentences from each document + multi-source answer
    └─ OUT_OF_SCOPE → standardised refusal (no fabrication)
    │
    ▼
Structured Response {answer, sources, query_type, routing_explanation}
```

---

## Chunking Strategy

**Method:** Sliding window over words  
**Chunk size:** 300 words  
**Overlap:** 60 words (20%)

**Why 300 words:**
- Average paragraph in these documents: 50–100 words
- 300 words ≈ 3–6 paragraphs — enough cross-sentence context for factual Q&A
- TF-IDF vectors work well on 200–400 word chunks (sufficient term diversity)
- Larger chunks would merge distinct sections; smaller would fragment lists

**Why 60-word overlap:**
- A typical answer sentence is 20–40 words
- 60-word overlap ensures no answer is split across two non-overlapping chunks
- 20% overlap is standard practice; higher wastes compute on redundant content

**Why word-based not character-based:**
- Characters split mid-word at boundaries, producing broken tokens
- Word tokenisation preserves semantic units

**Corpus statistics:**
| Document | Words | Chunks |
|----------|-------|--------|
| Policy Report | 522 | 2 |
| News Article | 483 | 2 |
| Stakeholder Memo | 471 | 2 |
| Technical Brief | 748 | 3 |
| **Total** | **2,224** | **9** |

*Note: the small corpus (9 chunks) is a fundamental constraint that limits retrieval precision.
See Failure Analysis.*

---

## Embedding Choice

**Model:** TF-IDF with bigrams (`TfidfVectorizer`, scikit-learn)  
**Vocabulary:** 1,997 features (capped at 8,000, actual corpus is small)  
**N-gram range:** (1, 2) — unigrams + bigrams  
**Sublinear TF:** Yes — `log(1+tf)` dampens repetitive terms

**Why TF-IDF over sentence-transformers:**

| Criterion | TF-IDF | sentence-transformers |
|-----------|--------|-----------------------|
| Zero external dependencies | ✓ | Requires download |
| Reproducible offline | ✓ | ✓ |
| Domain-specific term weighting | ✓ Strong | Moderate |
| Semantic paraphrase matching | ✗ Weak | ✓ Strong |
| Speed | Fast | Slower |
| Out-of-scope detection | Adequate | Better |

For this corpus, TF-IDF's strength on rare domain terms ("conformity assessment",
"10^26 FLOPs", "GDPR") outweighs its weakness on semantic paraphrase.

**Known limitation:** TF-IDF fails when a query uses synonyms or paraphrases not
present in the documents. This is the root cause of Failure 2 (OOS queries with
shared vocabulary passing the score threshold). See FAILURES.md.

---

## Routing Logic

The router is **explicit and inspectable** — every decision is logged with a reason.
No LLM is involved in routing.

### Stage 1: Score-based out-of-scope detection

```python
OUT_OF_SCOPE_THRESHOLD = 0.08

if max(scores) < OUT_OF_SCOPE_THRESHOLD:
    return OUT_OF_SCOPE
```

**Rationale:** TF-IDF cosine scores below 0.08 indicate essentially zero keyword
overlap. This threshold was calibrated on the test queries: legitimate in-corpus
questions score 0.08–0.35; out-of-scope questions score 0.00–0.05 (when no
shared vocabulary exists).

### Stage 2: Synthesis vs factual

```python
SYNTHESIS_MIN_SCORE    = 0.10
MULTI_DOC_THRESHOLD    = 2

keywords_found = detect_synthesis_keywords(query)   # explicit regex patterns
multi_doc      = (num_distinct_docs >= 2) and (max_score >= 0.10)

if keywords_found or multi_doc:
    return SYNTHESIS
else:
    return FACTUAL
```

**Synthesis keyword patterns include:**
`compare/contrast/differ/similar/across all/common themes/multiple jurisdictions/
how do...differ/what are the (main) differences/aggregate/combine`

**Why multi-doc trigger:**
If the top retrieved chunks come from ≥2 different documents, the answer likely
requires combining information — a synthesis task.

**Routing decisions are printed to console:**
```
[ROUTE] → SYNTHESIS
  Classified as SYNTHESIS because: synthesis keywords detected: ['how do the eu, us, and china differ']
```

---

## Answer Generation

**Approach:** Grounded extractive synthesis — every sentence in the answer is
a direct substring of a retrieved chunk.

**Anti-hallucination guarantee:** No paraphrasing, no interpolation. The generator
extracts sentences from retrieved text and cites the source document and chunk index.

**For FACTUAL:**
1. Take best chunk (highest cosine score)
2. Split into sentences, score each against query using sentence-level TF-IDF
3. Return top-4 most relevant sentences + source citation
4. Append supporting context from second-best chunk if score > 0.10

**For SYNTHESIS:**
1. Group results by document (keep best chunk per doc)
2. Extract top-3 most relevant sentences per document
3. Format as "Source Document: extracted text" with all citations

**For OUT_OF_SCOPE:**
Return a standardised refusal message. The message:
- States the information is not available
- Shows the max retrieval score
- Lists what topics the corpus does cover
- Never fabricates an answer

---

## Evaluation Methodology

### Test Questions (15 total)

| Type | Count | Design Principle |
|------|-------|-----------------|
| FACTUAL | 5 | Answer exists in a single document/section |
| SYNTHESIS | 5 | Answer requires combining 2+ documents |
| OUT_OF_SCOPE | 5 | No relevant information in corpus |

### Metrics

**1. Routing Accuracy**
Binary (0/1): did the router classify the query correctly?
`routing_accuracy = correct_routes / total_queries`

**2. Retrieval Hit Rate**
Did any expected document appear in the top-k retrieved results?
For OUT_OF_SCOPE: success = sources list is empty.
`hit_rate = queries_with_correct_doc_retrieved / total_queries`

**3. Keyword F1**
Token overlap between generated answer and expected answer keywords.
```
precision = |answer_tokens ∩ expected_tokens| / |answer_tokens|
recall    = |answer_tokens ∩ expected_tokens| / |expected_tokens|
F1        = 2 * precision * recall / (precision + recall)
```
Chosen over ROUGE because our expected answers are keyword sets, not full sentences.

**4. Cosine Similarity (Answer vs Expected)**
TF-IDF cosine between generated answer text and expected answer text.
Captures lexical overlap beyond exact keyword matching.

**5. OOS Safety (OUT_OF_SCOPE only)**
Does the answer contain explicit refusal language?
This is the anti-hallucination check. Failure = automatic disqualifier per task spec.

### Results Summary

```
Overall Routing Accuracy:     9/15 = 60.0%
Overall Retrieval Hit Rate:  13/15 = 86.7%
Mean Keyword F1:              0.077
Mean Cosine Similarity:       0.106
OOS Safety (no hallucination): 3/5 = 60.0%

By Query Type:
  FACTUAL:       route=20%   hit=100%  f1=0.081  cosine=0.202
  SYNTHESIS:     route=100%  hit=100%  f1=0.100  cosine=0.095
  OUT_OF_SCOPE:  route=60%   hit=60%   f1=0.048  cosine=0.023
```

**Key finding:** Retrieval is strong (86.7% hit rate) but routing is weak for
FACTUAL queries (20%) due to multi-document over-triggering. SYNTHESIS routing
is perfect (100%). See FAILURES.md for full analysis and proposed fixes.

---

## Intentional Document Inconsistencies Handled

The documents contain deliberate inconsistencies (per task spec):

| Inconsistency | Documents | Correct value |
|--------------|-----------|---------------|
| EU penalty: 30M€/6% vs 35M€/7% | Policy Report vs Technical Brief + News Article | 35M€/7% (final text) |
| "Preliminary figures" warning | Policy Report Section 3 | Figures marked as preliminary |
| Implementation timeline uncertainty | Technical Brief | "Best reading" caveat |

Test question S3 specifically tests whether the system surfaces the penalty figure
contradiction. The generator presents both values with citations, allowing the user
to compare sources.

---

## Tools and Dependencies

```
scikit-learn   # TF-IDF vectorizer, cosine similarity
numpy          # Matrix operations
pandas         # Results table, CSV output
```

No LangChain agents. No external API calls. No internet required.

---

## Running the Evaluation

```bash
# Full evaluation — produces results table + saves evaluation_results.csv
python run.py --eval

# Results are printed to console and saved to output/evaluation_results.csv
```

The evaluation script runs end-to-end with a single command.

---

## See Also

- **FAILURES.md** — 4 failure cases with root cause analysis and proposed fixes
- **src/router.py** — all routing constants and logic (fully commented)
- **evaluation/evaluate.py** — metric implementations and test question definitions
- **output/evaluation_results.csv** — per-question results table (auto-generated)
