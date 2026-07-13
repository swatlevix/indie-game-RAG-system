# Steam Games RAG System: Production API & Automated Evaluation

Citations-enabled Steam Games Dataset RAG with a **FastAPI** backend, a thin **CLI**, and a **Ragas** evaluation pipeline. Retrieval uses Supabase `pgvector`; embeddings and generation run through Ollama.

## Architecture

| Surface | Entry | Shared core |
|---------|-------|-------------|
| REST API | `main.py` → `POST /api/v1/query` | `rag_pipeline.py` |
| CLI | `cli.py` (one-shot or REPL) | `rag_pipeline.py` |
| Evaluation | `evaluate_rag.py` | live pipeline + Ragas judges |

## Prerequisites

- Python 3.12+
- [Ollama](https://ollama.com/) running locally
- A [Supabase](https://supabase.com/) project with `pgvector` enabled

```bash
ollama pull embeddinggemma