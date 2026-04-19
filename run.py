#!/usr/bin/env python3
"""
run.py — Single command entry point for the agentic RAG system.

Usage:
    python run.py                    # run demo (3 query types)
    python run.py --eval             # run full 15-question evaluation
    python run.py --query "..."      # answer a single question
    python run.py --interactive      # interactive REPL
    python run.py --rebuild          # force rebuild vector store

Examples:
    python run.py --query "What are the EU AI Act penalties?"
    python run.py --eval
"""

import sys
import argparse
from pathlib import Path

# Ensure src/ on path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent / "evaluation"))

from agent import build_agent, RAGAgent
from vector_store import STORE_PATH


def demo(agent: RAGAgent) -> None:
    """Show one example of each query type."""
    demos = [
        ("FACTUAL",      "What are the penalties for violating prohibited AI systems under the EU AI Act?"),
        ("SYNTHESIS",    "How do the EU, US, and China differ in their approach to AI regulation?"),
        ("OUT_OF_SCOPE", "What is the best programming language for building neural networks?"),
    ]
    print("\n" + "="*70)
    print("DEMO: Agentic RAG over AI Regulation Documents")
    print("="*70)

    for expected_type, query in demos:
        print(f"\n{'─'*70}")
        print(f"EXPECTED TYPE: {expected_type}")
        response = agent.query(query)
        print(f"\n→ Query type:  {response['query_type']}")
        print(f"→ Routing:     {response['routing_explanation'][:100]}...")
        print(f"\n→ Answer:\n{response['answer'][:600]}")
        if len(response['answer']) > 600:
            print("  [... truncated for display ...]")


def main():
    parser = argparse.ArgumentParser(description="Agentic RAG over AI Regulation Documents")
    parser.add_argument("--eval",        action="store_true", help="Run full evaluation")
    parser.add_argument("--interactive", action="store_true", help="Interactive REPL")
    parser.add_argument("--rebuild",     action="store_true", help="Force rebuild vector store")
    parser.add_argument("--query",       type=str,            help="Answer a single question")
    args = parser.parse_args()

    # Force rebuild if requested
    if args.rebuild and STORE_PATH.exists():
        STORE_PATH.unlink()
        print("Removed existing vector store — will rebuild.")

    agent = build_agent()

    if args.query:
        response = agent.query(args.query)
        print(f"\nQuery Type: {response['query_type']}")
        print(f"Routing:    {response['routing_explanation']}")
        print(f"\nAnswer:\n{response['answer']}")

    elif args.eval:
        from evaluate import run_evaluation, print_results_table, save_results_csv
        results = run_evaluation(agent)
        print_results_table(results)
        save_results_csv(results)

    elif args.interactive:
        agent.interactive()

    else:
        demo(agent)


if __name__ == "__main__":
    main()
