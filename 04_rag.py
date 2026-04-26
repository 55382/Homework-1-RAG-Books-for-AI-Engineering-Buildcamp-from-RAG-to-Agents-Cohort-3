"""
Step 4 & 5 — Search, full RAG, and token counting

Q4: Which book does the top search result come from?
Q5: How many input tokens does one RAG query use?
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(".env"))

from groq import Groq
from gitsource import chunk_documents
from minsearch import Index


TEXT_DIR = Path("books_text")
CHUNK_SIZE = 100
CHUNK_STEP = 50
MODEL = "llama-3.1-8b-instant"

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


# ── build index ───────────────────────────────────────────────────────────────

def build_index_from_dir(text_dir: Path = TEXT_DIR) -> Index:
    md_files = sorted(text_dir.glob("*.md"))
    documents = []
    for path in md_files:
        raw = path.read_text(encoding="utf-8")
        lines = [line for line in raw.splitlines() if line.strip()]
        documents.append({"source": path.name, "content": lines})

    raw_chunks = chunk_documents(documents, size=CHUNK_SIZE, step=CHUNK_STEP)
    prepared = [
        {"source": c["source"], "content": "\n".join(c["content"])}
        for c in raw_chunks
    ]

    index = Index(text_fields=["content", "source"], keyword_fields=[])
    index.fit(prepared)
    return index


# ── RAG helpers ───────────────────────────────────────────────────────────────

def build_prompt(question: str, search_results: list[dict]) -> str:
    context = json.dumps(search_results, indent=2)
    return PROMPT_TEMPLATE.format(question=question, context=context)


def search(index: Index, question: str, num_results: int = 3) -> list[dict]:
    return index.search(question, num_results=num_results)


def llm_with_tokens(
    client: Groq,
    user_prompt: str,
    instructions: str,
    model: str = MODEL,
) -> tuple[str, int, int]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = response.choices[0].message.content
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    return answer, input_tokens, output_tokens


def rag(client: Groq, index: Index, query: str) -> dict:
    results = search(index, query)
    prompt = build_prompt(query, results)
    answer, input_tokens, output_tokens = llm_with_tokens(client, prompt, INSTRUCTIONS)
    return {
        "query": query,
        "answer": answer,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "top_source": results[0]["source"] if results else None,
    }


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Add it to your .env file or run: set GROQ_API_KEY=gsk_..."
        )

    client = Groq(api_key=api_key)

    print("Building index...")
    index = build_index_from_dir()

    query = "python function definition"

    # Q4
    print(f"\n=== Q4: Top search result ===")
    results = search(index, query)
    print(f"  Query      : {query!r}")
    print(f"  Top source : {results[0]['source']}")

    # Q5
    print(f"\n=== Q5: Full RAG with token count ===")
    response = rag(client, index, query)
    print(f"  Query         : {response['query']!r}")
    print(f"  Input tokens  : {response['input_tokens']:,}")
    print(f"  Output tokens : {response['output_tokens']:,}")
    print(f"\n  Answer:\n{response['answer']}")


if __name__ == "__main__":
    main()
