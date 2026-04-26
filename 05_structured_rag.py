"""
Step 6 — Structured output RAG with Groq (JSON mode)

Q6: How many MORE input tokens does structured output use vs unstructured (Q5)?
"""

import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(".env"))

from groq import Groq
from pydantic import BaseModel, Field
from gitsource import chunk_documents
from minsearch import Index


TEXT_DIR = Path("books_text")
CHUNK_SIZE = 100
CHUNK_STEP = 50
MODEL = "llama-3.3-70b-versatile"


# ── Pydantic response model ───────────────────────────────────────────────────

class RAGResponse(BaseModel):
    answer: str = Field(description="The main answer to the user's question in markdown")
    found_answer: bool = Field(description="True if relevant information was found in the documentation")
    confidence: float = Field(description="Confidence score from 0.0 to 1.0")
    confidence_explanation: str = Field(description="Explanation about the confidence level")
    answer_type: Literal["how-to", "explanation", "troubleshooting", "comparison", "reference"] = Field(
        description="The category of the answer"
    )
    followup_questions: list[str] = Field(description="Suggested follow-up questions")


# ── index builder ─────────────────────────────────────────────────────────────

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

JSON_SCHEMA_INSTRUCTION = """

Respond ONLY with a valid JSON object with exactly these fields:
{
  "answer": "your answer in markdown",
  "found_answer": true or false,
  "confidence": a float between 0.0 and 1.0,
  "confidence_explanation": "why you have this confidence level",
  "answer_type": one of "how-to" or "explanation" or "troubleshooting" or "comparison" or "reference",
  "followup_questions": ["question 1", "question 2", "question 3"]
}
No extra text, no markdown fences, just the JSON object.
"""


def build_prompt(question: str, search_results: list[dict]) -> str:
    context = json.dumps(search_results, indent=2)
    return PROMPT_TEMPLATE.format(question=question, context=context)


def search(index: Index, question: str, num_results: int = 5) -> list[dict]:
    return index.search(question, num_results=num_results)


# ── unstructured LLM call (baseline from Q5) ─────────────────────────────────

def llm_unstructured(
    client: Groq, user_prompt: str, instructions: str
) -> tuple[str, int, int]:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": user_prompt},
        ],
    )
    answer = response.choices[0].message.content
    return answer, response.usage.prompt_tokens, response.usage.completion_tokens


# ── structured LLM call (JSON mode) ──────────────────────────────────────────

def llm_structured(
    client: Groq, user_prompt: str, instructions: str
) -> tuple[RAGResponse, int, int]:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": instructions + JSON_SCHEMA_INSTRUCTION},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    data = json.loads(raw)
    parsed = RAGResponse(**data)
    return parsed, response.usage.prompt_tokens, response.usage.completion_tokens


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY is not set. Add it to your .env file.")

    client = Groq(api_key=api_key)

    print("Building index...")
    index = build_index_from_dir()

    query = "python function definition"
    results = search(index, query)
    prompt = build_prompt(query, results)

    print(f"\n=== Unstructured (baseline from Q5) ===")
    _, input_tokens_base, output_tokens_base = llm_unstructured(client, prompt, INSTRUCTIONS)
    print(f"  Input tokens  : {input_tokens_base:,}")
    print(f"  Output tokens : {output_tokens_base:,}")

    print(f"\n=== Structured output (Q6) ===")
    parsed, input_tokens_struct, output_tokens_struct = llm_structured(client, prompt, INSTRUCTIONS)
    print(f"  Input tokens  : {input_tokens_struct:,}")
    print(f"  Output tokens : {output_tokens_struct:,}")

    diff = input_tokens_struct - input_tokens_base
    print(f"\n=== Token difference (Q6 answer) ===")
    print(f"  Extra input tokens from structured output: {diff:,}")

    print(f"\n=== Structured answer ===")
    print(f"  Answer type      : {parsed.answer_type}")
    print(f"  Found answer     : {parsed.found_answer}")
    print(f"  Confidence       : {parsed.confidence:.2f}")
    print(f"  Confidence note  : {parsed.confidence_explanation}")
    print(f"  Follow-up Qs     : {parsed.followup_questions}")
    print(f"\n  Answer:\n{parsed.answer}")


if __name__ == "__main__":
    main()
