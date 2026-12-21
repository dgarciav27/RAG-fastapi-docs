# RAG over FastAPI Docs

> End-to-end **Retrieval-Augmented Generation** pipeline that answers questions about [FastAPI](https://fastapi.tiangolo.com/) using **only** the official documentation, with inline citations and a reproducible evaluation.

Built from scratch without LangChain or LlamaIndex. 

---

## What it does

- **Ingests** the official FastAPI docs directly from the source repository (Markdown, not scraped HTML — stable and versioned).
- **Chunks** documents by Markdown headers (H2/H3), preserving semantic coherence instead of cutting blindly by character count.
- **Embeds** chunks with `all-MiniLM-L6-v2` and stores them in a persistent **ChromaDB** collection.
- **Retrieves** the top-k most relevant chunks for a query using cosine similarity.
- **Generates** an answer with an LLM that is *constrained to the retrieved context* and **must cite sources** as `[1]`, `[2]`, …
- **Evaluates** retrieval quality against a hand-labeled golden set with **hit@k** and **MRR**.

---

## 📊 Results

Evaluated on a 16-question golden set (`data/golden_set.json`), each labeled with the expected source document:

| Metric      | Value |
|-------------|-------|
| **hit@4**   | **1.00** |
| **MRR**     | **0.927** |
| Chunks      | 676 |
| Embed model | `all-MiniLM-L6-v2` (384-dim) |

- **hit@4 = 1.00** — every question retrieves the expected source document
  within the top 4 results.
- **MRR = 0.927** — the expected document is, on average, at rank ~1.08
  (i.e. almost always the first result).

> Retrieval quality was measured by checking whether the expected source document appears in the top-k results and at which rank (reciprocal rank).

**Chunking ablation** (same golden set, same embedder):

| `max_chars` | chunks | hit@4 | MRR |
|---|---|---|---|
| 800 | 976 | 1.000 | 0.875 |
| **1500** | **676** | **1.000** | **0.927** |
| 2500 | 437 | 0.938 | 0.875 |

`max_chars=1500` with 100-char overlap was chosen because it gives the
best MRR (0.927) while keeping the index small (676 chunks). Larger
chunks (2500) lose retrieval precision; smaller chunks (800) don't
improve hit@4 and rank the correct document slightly worse on average.

## Project structure

```text
rag-fastapi-docs/
│
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── src/
│   ├── ingest.py        # Download and clean Markdown files from the FastAPI repository
│   ├── chunking.py      # Header-aware text chunking
│   ├── index.py         # Generate embeddings and persist them in ChromaDB
│   ├── retriever.py     # Cosine similarity-based top-k retrieval
│   ├── generate.py      # Prompt construction and LLM generation with citations
│   ├── evaluate.py      # Hit@k and MRR evaluation on the golden set
│   └── app.py           # Streamlit chat interface
│
├── data/
│   ├── golden_set.json  # 16 questions with expected source documents
│   └── chroma/          # Persistent vector store (~2 MB)
│
├── notebooks/
│   └── 01_pipeline_colab.ipynb
│
└── tests/
    └── test_chunking.py
```
