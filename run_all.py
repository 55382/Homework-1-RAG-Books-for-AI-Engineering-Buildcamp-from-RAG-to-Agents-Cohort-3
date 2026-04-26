"""
run_all.py — Run the full homework pipeline end to end.

Usage:
    OPENAI_API_KEY=sk-... python run_all.py
"""

import json
import os
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
load_dotenv()
from markitdown import MarkItDown
from gitsource import chunk_documents
from minsearch import Index
from openai import OpenAI
from pydantic import BaseModel, Field


# ── config ────────────────────────────────────────────────────────────────────

BOOKS_DIR = Path("books")
TEXT_DIR = Path("books_text")
CHUNK_SIZE = 100
CHUNK_STEP = 50
MODEL = "gpt-4o-mini"
QUERY = "python function definition"

INSTRUCTIONS = """
You're a course assistant, your task is to answer the QUESTION from the
course students using the provided CONTEXT
""".strip()

PROMPT_TEMPLATE = """
<QUESTION>
{question}
</QUESTION>

<CONTEXT>
{context}
</CONTEXT>
""".strip()


# ── Pydantic model ────────────────────────────────────────────────────────────

class RAGResponse(BaseModel):
    answer: str = Field(description="The main answer to the user's question in markdown")
    found_answer: bool = Field(description="True if relevant information was found in the documentation")
    confidence: float = Field(description="Confidence score from 0.0 to 1.0")
    confidence_explanation: str = Field(description="Explanation about the confidence level")
    answer_type: Literal["how-to", "explanation", "troubleshooting", "comparison", "reference"] = Field(
        description="The category of the answer"
    )
    followup_questions: list[str] = Field(description="Suggested follow-up questions")


# ── step helpers ──────────────────────────────────────────────────────────────

def step1_check_books():
    """Verify books are downloaded."""
    pdfs = list(BOOKS_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs found in '{BOOKS_DIR}'. Run 01_download_books.py first."
        )
    print(f"  Found {len(pdfs)} PDF(s) in '{BOOKS_DIR}'")
    return pdfs


def step2_convert(pdfs: list[Path]):
    """Convert PDFs to markdown (skip if already done)."""
    TEXT_DIR.mkdir(exist_ok=True)
    md = MarkItDown()
    for pdf in pdfs:
        dest = TEXT_DIR / (pdf.stem + ".md")
        if dest.exists():
            print(f"  Already converted: {dest.name}")
            continue
        print(f"  Converting: {pdf.name}")
        result = md.convert(str(pdf))
        dest.write_text(result.text_content, encoding="utf-8")

    think_python = next(TEXT_DIR.glob("*think_python*"), None) or next(TEXT_DIR.glob("*thinkpython*"), None)
    if think_python:
        lines = think_python.read_text(encoding="utf-8").count("\n")
        print(f"  Think Python lines: {lines:,}")


def step3_chunk_and_index() -> tuple[list[dict], Index]:
    """Chunk all markdown files and build minsearch index."""
    md_files = sorted(TEXT_DIR.glob("*.md"))
    documents = []
    for path in md_files:
        raw = path.read_text(encoding="utf-8")
        lines = [line for line in raw.splitlines() if line.strip()]
        documents.append({"source": path.name, "content": lines})

    raw_chunks = chunk_documents(documents, size=CHUNK_SIZE, step=CHUNK_STEP)
    chunks = [
        {"source": c["source"], "content": "\n".join(c["content"])}
        for c in raw_chunks
    ]

    think_python_chunks = [c for c in chunks if "think_python" in c["source"]]
    print(f"  Think Python chunks : {len(think_python_chunks):,}  (Q2)")
    print(f"  Total chunks        : {len(chunks):,}  (Q3)")

    index = Index(text_fields=["content", "source"], keyword_fields=[])
    index.fit(chunks)
    return chunks, index


def step4_search(index: Index):
    """Q4: Which book does the top result come from?"""
    results = index.search(QUERY, num_results=5)
    print(f"  Top result source: {results[0]['source']}  (Q4)")
    return results


def step5_rag(client: OpenAI, index: Index) -> int:
    """Q5: Full RAG with token counting."""
    results = index.search(QUERY, num_results=5)
    prompt = PROMPT_TEMPLATE.format(
        question=QUERY,
        context=json.dumps(results, indent=2),
    )
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": prompt},
    ]
    response = client.chat.completions.create(model=MODEL, messages=messages)
    input_tokens = response.usage.prompt_tokens
    print(f"  Input tokens (unstructured): {input_tokens:,}  (Q5)")
    print(f"  Answer:\n{response.choices[0].message.content}\n")
    return input_tokens


def step6_structured_rag(client: OpenAI, index: Index, baseline_tokens: int):
    """Q6: Structured output with Pydantic, compare token counts."""
    results = index.search(QUERY, num_results=5)
    prompt = PROMPT_TEMPLATE.format(
        question=QUERY,
        context=json.dumps(results, indent=2),
    )
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": prompt},
    ]
    response = client.beta.chat.completions.parse(
        model=MODEL,
        messages=messages,
        response_format=RAGResponse,
    )
    input_tokens = response.usage.prompt_tokens
    diff = input_tokens - baseline_tokens
    parsed: RAGResponse = response.choices[0].message.parsed

    print(f"  Input tokens (structured): {input_tokens:,}")
    print(f"  Extra tokens vs Q5       : {diff:,}  (Q6)")
    print(f"  Answer type              : {parsed.answer_type}")
    print(f"  Confidence               : {parsed.confidence:.2f}")
    print(f"  Follow-up questions      : {parsed.followup_questions}")


# ── orchestrator ──────────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Set OPENAI_API_KEY before running.")

    client = OpenAI(api_key=api_key)

    print("\n=== Step 1: Check PDFs ===")
    pdfs = step1_check_books()

    print("\n=== Step 2: Convert PDFs → Markdown (Q1) ===")
    step2_convert(pdfs)

    print("\n=== Step 3: Chunk & Index (Q2, Q3) ===")
    chunks, index = step3_chunk_and_index()

    print("\n=== Step 4: Search (Q4) ===")
    step4_search(index)

    print("\n=== Step 5: Full RAG (Q5) ===")
    baseline_tokens = step5_rag(client, index)

    print("\n=== Step 6: Structured RAG (Q6) ===")
    step6_structured_rag(client, index, baseline_tokens)

    print("\nAll steps complete.")


if __name__ == "__main__":
    main()
