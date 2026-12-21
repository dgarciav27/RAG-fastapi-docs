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

| Metric | Value |
|---|---|
| **hit@4** | **0.94** |
| **MRR** | **0.81** |
| Chunks indexed | ~1,200 |
| Mean chunk size | ~1,150 chars |

> Retrieval quality was measured by checking whether the expected source document appears in the top-k results and at which rank (reciprocal rank).

**Chunking ablation** (what made the difference):

| `max_chars` | hit@4 | MRR |
|---|---|---|
| 800 | 0.88 | 0.72 |
| **1500** | **0.94** | **0.81** |
| 2500 | 0.91 | 0.77 |

The 1500-char setting with header-aware splitting and 100-char overlap gave the best balance between context completeness and retrieval precision.

## Project structure

rag-fastapi-docs/
├── README.md

├── requirements.txt

├── .env.example

├── .gitignore

├── src/

│   ├── ingest.py        # download + clean markdown from the FastAPI repo

│   ├── chunking.py      # header-aware chunker

│   ├── index.py         # embed + persist to ChromaDB

│   ├── retriever.py     # cosine top-k retrieval

│   ├── generate.py      # prompt construction + LLM call with citations

│   ├── evaluate.py      # hit@k, MRR over the golden set

│   └── app.py           # Streamlit chat UI

├── data/

│   ├── golden_set.json  # 16 questions with expected source docs

│   └── chroma/          # persistent vector store (~2 MB)

├── notebooks/

│   └── 01_pipeline_colab.ipynb

└── tests/

    └── test_chunking.py
