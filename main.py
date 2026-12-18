from __future__ import annotations

import argparse
import sys

from src.evaluator import evaluate_questions
from src.llm import MissingAPIKeyError
from src.rag import HearthFibreRAG


def run_interactive(rag: HearthFibreRAG) -> None:
    """Start the interactive CLI chatbot."""
    print("Hearth Fibre Help Centre Bot (type 'exit' to quit)")
    print("-" * 52)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            result = rag.ask(question)
            print(f"\nBot: {result['answer']}")
            sources = ";".join(result["article_ids"]) if result["article_ids"] else "None"
            print(f"Sources: {sources}")
        except MissingAPIKeyError as exc:
            print(f"\nConfiguration error: {exc}")
            print("Add GEMINI_API_KEY to .env and try again.")
        except Exception as exc:
            print(f"\nError: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hearth Fibre Help Centre Bot (CLI RAG)"
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Process data/questions.csv and generate outputs/answers.csv.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the FAISS vector index from data/articles/.",
    )
    args = parser.parse_args()

    try:
        rag = HearthFibreRAG(rebuild=args.rebuild)
    except Exception as exc:
        print(f"Failed to initialize RAG pipeline: {exc}", file=sys.stderr)
        return 1

    if args.rebuild and not args.evaluate:
        print(f"Vector index rebuilt successfully ({len(rag.retriever.chunks)} chunks).")
        if len(sys.argv) == 2:
            return 0

    if args.evaluate:
        try:
            out_path = evaluate_questions(rag)
            print(f"Saved evaluation results to {out_path}")
            return 0
        except MissingAPIKeyError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"Evaluation failed: {exc}", file=sys.stderr)
            return 1

    run_interactive(rag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
