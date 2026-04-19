"""
agent.py — Top-level agentic Q&A orchestrator.

AGENT ARCHITECTURE:
━━━━━━━━━━━━━━━━━━
Query → [Router pre-screen] → [Retrieve] → [Route] → [Generate] → Answer

The agent does NOT use LangChain agents. Each step is explicit and inspectable.

Flow:
  1. receive query
  2. retrieve top-K chunks from vector store
  3. route_query() classifies FACTUAL / SYNTHESIS / OUT_OF_SCOPE
  4. generate_answer() dispatches to correct generator
  5. return structured response with full audit trail
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional

# Ensure src/ is on path when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from ingestion    import ingest_documents, save_index, load_index, INDEX_PATH
from vector_store import TFIDFVectorStore, STORE_PATH
from router       import route_query, TOP_K_FOR_ROUTING
from generator    import generate_answer


class RAGAgent:
    """
    Agentic Q&A system over AI regulation documents.
    Combines retrieval, routing, and generation in an inspectable pipeline.
    """

    def __init__(self, top_k: int = 5, verbose: bool = True):
        self.top_k   = top_k
        self.verbose = verbose
        self.store: Optional[TFIDFVectorStore] = None

    def build(self, data_dir: Path = None) -> None:
        """Full build: ingest → embed → index. Saves to output/."""
        from ingestion import DATA_DIR
        data_dir = data_dir or DATA_DIR

        print("\n[1/3] Ingesting documents...")
        chunks = ingest_documents(data_dir)
        save_index(chunks)

        print("\n[2/3] Building vector store...")
        self.store = TFIDFVectorStore()
        self.store.build(chunks)
        self.store.save()
        print("\n[3/3] Agent ready.\n")

    def load(self) -> None:
        """Load pre-built index and vector store."""
        self.store = TFIDFVectorStore.load(STORE_PATH)

    def query(self, question: str) -> Dict[str, Any]:
        """
        Process one question through the full pipeline.
        Returns a structured response dict.
        """
        if self.store is None:
            raise RuntimeError("Agent not initialized. Call build() or load() first.")

        if self.verbose:
            print(f"\n{'='*65}")
            print(f"QUERY: {question}")
            print(f"{'='*65}")

        # Step 1: Retrieve
        results = self.store.retrieve(question, top_k=self.top_k)

        if self.verbose:
            print(f"\n[RETRIEVE] Top {len(results)} chunks:")
            for r in results:
                print(f"  [{r['score']:.4f}] {r['chunk']['chunk_id']}")

        # Step 2: Route
        decision = route_query(question, results)

        if self.verbose:
            print(f"\n[ROUTE] → {decision.query_type}")
            print(f"  {decision.explanation}")

        # Step 3: Generate
        response = generate_answer(question, decision)

        if self.verbose:
            print(f"\n[ANSWER]")
            print(f"{response['answer']}")

        return response

    def interactive(self) -> None:
        """Simple interactive REPL."""
        print("\n" + "="*65)
        print("  Agentic RAG Q&A — AI Regulation Documents")
        print("  Type 'quit' to exit")
        print("="*65)
        while True:
            try:
                question = input("\nYour question: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            response = self.query(question)
            print(f"\nQuery type: {response['query_type']}")
            print(f"Routing:    {response['routing_explanation']}")


def build_agent() -> RAGAgent:
    """Build or load agent, whichever is available."""
    agent = RAGAgent(verbose=True)
    if STORE_PATH.exists():
        print("Loading pre-built vector store...")
        agent.load()
    else:
        print("Building agent from scratch...")
        agent.build()
    return agent


if __name__ == "__main__":
    agent = build_agent()

    demo_queries = [
        # Factual
        "What are the penalties for violating the EU AI Act?",
        # Synthesis
        "How do the EU, US, and China differ in their approach to AI regulation?",
        # Out of scope
        "What programming language is best for building neural networks?",
    ]

    print("\n" + "="*65)
    print("DEMO: Three query types")
    print("="*65)

    for q in demo_queries:
        response = agent.query(q)
        print(f"\nTYPE: {response['query_type']}")
        print("-"*50)
