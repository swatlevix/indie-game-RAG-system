import argparse
import sys
from rag_pipeline import run_rag_pipeline

def print_citations(citations: list[dict[str, str]], matches: list[dict], *, verbose: bool = False) -> None:
    if not citations:
        return
    print("\nCitations:")
    for i, citation in enumerate(citations):
        source = citation.get("source_file", "unknown")
        snippet = citation.get("content_snippet", "").replace('\n', ' ')
        preview = snippet if len(snippet) <= 120 else snippet[:117] + "..."
        line = f"  [{i + 1}] {source}: {preview}"
        if verbose and i < len(matches):
            similarity = matches[i].get("similarity")
            if similarity is not None:
                line += f" (similarity score: {float(similarity):.2f})"
        print(line)

def ask_once(question: str, *, verbose: bool = False) -> None:
    answer, citations, matches = run_rag_pipeline(question)
    print(f"\nAnswer: {answer}")
    print_citations(citations, matches, verbose=verbose)

def repl(*, verbose: bool = False) -> None:
    print("= Game Dataset RAG Engine Tweak =")
    print("Type 'quit' or 'exit' to leave.")
    print("-" * 50)
    try:
        while True:
            user_input = input("game_rag> ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit"):
                break
            ask_once(user_input, verbose=verbose)
            print()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")
        sys.exit(0)

def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions against the Dataset RAG pipeline")
    parser.add_argument("question", nargs="*", help="One-shot question execution")
    parser.add_argument("--verbose", action="store_true", help="Show similarity scores")
    args = parser.parse_args()

    if args.question:
        ask_once(" ".join(args.question), verbose=args.verbose)
    else:
        repl(verbose=args.verbose)

if __name__ == "__main__":
    main()