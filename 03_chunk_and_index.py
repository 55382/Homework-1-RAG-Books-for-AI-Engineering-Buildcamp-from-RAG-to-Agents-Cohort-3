"""
Step 3 & 4 — Chunk documents and index with minsearch
"""

from pathlib import Path
from gitsource import chunk_documents
from minsearch import Index


TEXT_DIR = Path("books_text")

CHUNK_SIZE = 100
CHUNK_STEP = 50


# ── helpers ──────────────────────────────────────────────────────────────────

def load_documents(text_dir: Path = TEXT_DIR) -> list[dict]:
    """Read each markdown file → list of non-empty lines."""
    md_files = sorted(text_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(
            f"No markdown files found in '{text_dir}'. Run 02_convert_pdfs.py first."
        )

    documents = []
    for path in md_files:
        raw = path.read_text(encoding="utf-8")
        lines = [line for line in raw.splitlines() if line.strip()]
        documents.append({"source": path.name, "content": lines})
        print(f"  Loaded '{path.name}'  ({len(lines):,} non-empty lines)")

    return documents


def prepare_chunks(documents: list[dict]) -> list[dict]:
    """Chunk with sliding window and flatten lists to strings."""
    raw_chunks = chunk_documents(documents, size=CHUNK_SIZE, step=CHUNK_STEP)

    prepared = []
    for chunk in raw_chunks:
        prepared.append(
            {
                "source": chunk["source"],
                "content": "\n".join(chunk["content"]),
            }
        )
    return prepared


def build_index(chunks: list[dict]) -> Index:
    """Fit a minsearch index on the prepared chunks."""
    index = Index(
        text_fields=["content", "source"],
        keyword_fields=[],
    )
    index.fit(chunks)
    return index


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    print("=== Loading documents ===")
    documents = load_documents()

    print("\n=== Chunking ===")
    chunks = prepare_chunks(documents)
    print(f"  Total chunks across all books : {len(chunks):,}")

    think_python_chunks = [c for c in chunks if "think_python" in c["source"]]
    print(f"  Think Python chunks           : {len(think_python_chunks):,}")

    print("\n=== Indexing ===")
    index = build_index(chunks)
    print(f"  Documents indexed: {len(chunks):,}")

    print("\n=== Quick sanity search ===")
    results = index.search("python function definition", num_results=5)
    print(f"  Top result source: {results[0]['source']}")
    print(f"  Top result preview: {results[0]['content'][:200]!r}")

    return index, chunks


if __name__ == "__main__":
    main()
