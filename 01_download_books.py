"""
Step 1 — Download PDFs from books.csv
"""

import csv
import os
import urllib.request
from pathlib import Path


BOOKS_DIR = Path("books")
BOOKS_CSV = Path("D:\\Homework_AI_Bootcamp\\books.csv")


def download_books(csv_path: Path = BOOKS_CSV, output_dir: Path = BOOKS_DIR) -> None:
    output_dir.mkdir(exist_ok=True)

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Found {len(rows)} books to download.\n")

    for row in rows:
        # CSV columns may be named 'title' and 'url' or similar — adapt as needed
        title = row.get("title") or row.get("name") or list(row.values())[0]
        url = row["pdf_url"]  

        # Build a safe filename from the title
        safe_name = title.strip().lower().replace(" ", "_").replace("/", "_")
        dest = output_dir / f"{safe_name}.pdf"

        if dest.exists():
            print(f"  Already downloaded: {dest.name}")
            continue

        print(f"  Downloading: {title}")
        print(f"    URL: {url}")
        try:
            urllib.request.urlretrieve(url, dest)
            size_kb = dest.stat().st_size // 1024
            print(f"    Saved to {dest}  ({size_kb} KB)")
        except Exception as exc:
            print(f"    ERROR: {exc}")

    print("\nDone downloading.")


if __name__ == "__main__":
    download_books()
