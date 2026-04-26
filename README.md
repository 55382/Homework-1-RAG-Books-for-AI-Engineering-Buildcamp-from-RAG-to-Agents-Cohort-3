<<<<<<< HEAD
# RAG Homework — AI Engineering Buildcamp

A full RAG (Retrieval-Augmented Generation) pipeline built over Allen Downey's "Think" series books (Green Tea Press).

## Pipeline

1. **Download** PDFs from `books.csv`
2. **Convert** PDFs → Markdown with `markitdown`
3. **Chunk** documents with a sliding window (`gitsource`)
4. **Index** chunks with `minsearch`
5. **Search** and run full RAG queries
6. **Structured output** with Pydantic

## Setup

```bash
# Install uv if you don't have it
curl -Ls https://astral.sh/uv/install.sh | sh

# Install dependencies
uv add 'markitdown[pdf]' gitsource minsearch openai pydantic
```

Set your API key:
```bash
export OPENAI_API_KEY=your-key-here
```

## Running

```bash
# Step 1: Download books
python 01_download_books.py

# Step 2: Convert PDFs to markdown
python 02_convert_pdfs.py

# Step 3 & 4: Chunk and index
python 03_chunk_and_index.py

# Step 5: RAG query
python 04_rag.py

# Step 6: Structured output RAG
python 05_structured_rag.py
```

Or run everything end-to-end:
```bash
python run_all.py
```

## Results

| Question | Answer |
|---|---|
| Q1 — Lines in Think Python markdown | 14,268 |
| Q2 — Chunks for Think Python | 294 |
| Q3 — Total indexed documents | 1,319 |
| Q4 — Top result book for "python function definition" | Think Python |
| Q5 — Input tokens for RAG query | ~8,889 |
| Q6 — Extra tokens with structured output | ~424 |
=======
# Homework-1-RAG-Books-for-AI-Engineering-Buildcamp-from-RAG-to-Agents-Cohort-3
Just finished the RAG module: - Processed all Allen B. Downey's books - Extracted markdown with markitdown - Chunked documents for retrieval - Built a full RAG pipeline
>>>>>>> a8d06b5acb2f48c149ba4def756d6ccd955dd486
