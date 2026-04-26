"""
Step 2 — Convert PDFs → Markdown using markitdown
"""

from pathlib import Path
from markitdown import MarkItDown


BOOKS_DIR = Path("books")
TEXT_DIR = Path("books_text")


def convert_all_pdfs(books_dir: Path = BOOKS_DIR, text_dir: Path = TEXT_DIR) -> None:
    text_dir.mkdir(exist_ok=True)

    pdf_files = sorted(books_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in '{books_dir}'. Run 01_download_books.py first.")
        return

    print(f"Found {len(pdf_files)} PDF(s) to convert.\n")

    md = MarkItDown()

    for pdf_path in pdf_files:
        md_path = text_dir / (pdf_path.stem + ".md")

        if md_path.exists():
            print(f"  Already converted: {md_path.name}")
            continue

        print(f"  Converting: {pdf_path.name}  →  {md_path.name}")
        try:
            result = md.convert(str(pdf_path))
            md_path.write_text(result.text_content, encoding="utf-8")
            lines = result.text_content.count("\n")
            print(f"    Lines: {lines:,}")
        except Exception as exc:
            print(f"    ERROR: {exc}")

    print("\nChecking Think Python line count:")
    think_python_candidates = list(text_dir.glob("*think_python*")) + list(text_dir.glob("*thinkpython*"))
    for path in think_python_candidates:
        lines = path.read_text(encoding="utf-8").count("\n")
        print(f"  {path.name}: {lines:,} lines")

    print("\nDone converting.")


if __name__ == "__main__":
    convert_all_pdfs()
