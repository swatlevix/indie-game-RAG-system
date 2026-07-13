import argparse
import sys
from pathlib import Path

from chunking import chunk_text
from config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, EMBEDDING_MODEL
from db import get_supabase
from embedding import embed_text, health_check


def load_md_dataset(data_dir: Path) -> list[tuple[str, str]]:
    """
    Reads all Markdown (.md) files from the data directory.
    Each file is treated as one document.
    """
    docs = []

    md_files = list(data_dir.glob("*.md"))

    if not md_files:
        print(f"No Markdown (.md) files found in {data_dir}")
        return docs

    print(f"Found {len(md_files)} Markdown file(s).\n")

    for md_file in md_files:
        try:
            content = md_file.read_text(encoding="utf-8").strip()

            if not content:
                print(f"Skipped empty file: {md_file.name}")
                continue

            docs.append((md_file.name, content))
            print(f"Loaded: {md_file.name}")

        except Exception as e:
            print(f"Error reading {md_file.name}: {e}")

    return docs


def clear_table() -> None:
    supabase = get_supabase()
    supabase.table("game_knowledge").delete().neq("id", 0).execute()
    print("Cleared game_knowledge table.")


def ingest(data_dir: Path) -> int:
    if not health_check():
        print(
            f"Error: Ollama is not reachable. "
            f"Ensure it's running and you pulled {EMBEDDING_MODEL}"
        )
        sys.exit(1)

    docs = load_md_dataset(data_dir)

    if not docs:
        print(f"No Markdown documents found in {data_dir}")
        sys.exit(1)

    supabase = get_supabase()
    total_rows = 0

    print(f"\nStarting ingestion for {len(docs)} Markdown document(s)...\n")

    for source_file, content in docs:

        chunks = chunk_text(content, CHUNK_SIZE, CHUNK_OVERLAP)

        print(f"{source_file}: {len(chunks)} chunk(s)")

        for chunk_number, chunk in enumerate(chunks, 1):
            vector = embed_text(chunk)

            supabase.table("game_knowledge").insert(
                {
                    "content": chunk,
                    "source_file": source_file,
                    "embedding": vector,
                }
            ).execute()
            
            print(f"Added {chunk}")
            
            total_rows += 1
            
            print(
                f"Chunk {chunk_number}/{len(chunks)} inserted successfully."
            )


        print(f"Finished: {source_file}\n")

    print("\n" + "=" * 80)
    print("Ingestion Completed Successfully")
    print("=" * 80)

    return total_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Markdown files into Supabase Vector Store"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(DATA_DIR),
        help="Directory containing Markdown (.md) files",
    )

    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear table before ingesting",
    )

    args = parser.parse_args()

    if args.clear:
        clear_table()

    total = ingest(args.data_dir)

    print(f"\nDone! Successfully embedded and inserted {total} document chunk(s).")


if __name__ == "__main__":
    main()
