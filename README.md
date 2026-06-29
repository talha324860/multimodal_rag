# Multimodal RAG Pipeline

End-to-end Retrieval-Augmented Generation pipeline that processes the **"Attention Is All You Need"** paper — extracting text, tables, and images — and answers questions using multimodal context.

![Pipeline Architecture](assets/pipeline.png)

## Architecture

| Stage | Description | Tool |
|-------|-------------|------|
| **Ingestion** | PDF → text + tables + images | `unstructured` (hi-res strategy) |
| **Chunking** | Title-based chunking + orphan table merge | `chunk_by_title` (max 3000 chars) → **28 final chunks** |
| **Summarization** | Multimodal chunks → search-optimized summaries | Groq Llama-4-Scout-17B |
| **Embedding** | 1024-dim dense vectors | Cohere `embed-english-v3.0` |
| **Vector Store** | Cosine similarity search | Qdrant (Docker) |
| **Hybrid Retrieval** | BM25 (sparse) + Dense (50/50 ensemble) | LangChain `EnsembleRetriever` |
| **Multi-query** | 5 query variants (RAG-Fusion pattern) | Groq Llama-4-Scout + outer RRF (k=60) |
| **Reranking** | Cross-encoder relevance scoring | Cohere `rerank-english-v3.0` |
| **Generation** | Multimodal answer (text + tables + images) | Groq Llama-4-Scout (multimodal) |
| **Memory** | History-aware query rewriting | Groq Llama-4-Scout |

## Evaluation Results

Custom **LLM-as-judge** evaluation (RAGAS-equivalent metrics). We implemented our own evaluation framework instead of using the RAGAS library due to Python 3.13 + LangChain v1 compatibility issues.

### Full Pipeline (rerank threshold = 0.75)

| Metric | Score |
|--------|-------|
| **Faithfulness** | 0.8462 |
| **Answer Relevancy** | 0.7802 |
| **Context Precision** | 1.0000 |
| **Context Recall** | 1.0000 |

> **Transparency note:** These scores are evaluated over **10 test questions** derived from the "Attention Is All You Need" paper, on a corpus of **28 chunks**. Context precision and recall are 1.0 because the strict rerank threshold (0.75) effectively filters out irrelevant chunks before they reach the LLM. This is a small, single-document corpus — results may differ on larger, multi-document datasets.

### Ablation Study

The notebook includes an ablation study comparing 4 pipeline configurations:

| Config | Description |
|--------|-------------|
| A: `dense_only` | Qdrant cosine similarity only |
| B: `hybrid` | + BM25 sparse retrieval (ensemble) |
| C: `hybrid_rerank` | + Cohere cross-encoder reranking |
| D: `full` | + Multi-query RAG-Fusion (current full pipeline) |

## Quick Start

### 1. Clone & setup environment

```bash
git clone https://github.com/<your-username>/multimodal_rag_project.git
cd multimodal_rag_project
cp .env.example .env
# Fill in your API keys in .env
```

### 2. Start Qdrant

```bash
docker compose up -d
```

### 3. Install dependencies

```bash
pip install groq cohere qdrant-client langchain langchain-cohere langchain-qdrant langchain-community rank-bm25 unstructured pandas numpy
```

### 4. Run the notebook

```bash
jupyter notebook rag_pro.ipynb
```

## Tech Stack

- **LLM**: [Groq](https://groq.com/) — Llama-4-Scout-17B (multimodal)
- **Embeddings**: [Cohere](https://cohere.com/) — embed-english-v3.0 (1024-dim)
- **Reranker**: [Cohere](https://cohere.com/) — rerank-english-v3.0
- **Vector DB**: [Qdrant](https://qdrant.tech/) (Docker, cosine distance)
- **Orchestration**: [LangChain](https://langchain.com/) — EnsembleRetriever, BM25Retriever
- **PDF Parsing**: [unstructured](https://unstructured.io/) — hi-res strategy with layout detection
- **Evaluation**: Custom LLM-as-judge (RAGAS-equivalent metrics)

## Project Structure

```
multimodal_rag_project/
├── rag_pro.ipynb             # Main notebook (full pipeline)
├── rag_pro.py                # Notebook generator script
├── generate_architecture.py  # Pipeline diagram generator
├── evaluation_final.json     # Evaluation results (10 questions, 28 chunks)
├── docker-compose.yml        # Qdrant vector DB
├── .env.example              # API key template
├── .gitignore
├── assets/
│   └── pipeline.png          # Architecture diagram
└── data/
    └── processed/            # Cached documents (gitignored)
```

## License

This project is for educational and portfolio purposes.
