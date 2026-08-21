# 🧠 Local RAG Knowledge Base

A production-ready Retrieval-Augmented Generation (RAG) backend API built with **FastAPI**, **ChromaDB**, and **Local LLMs** (Qwen / Llama 3).

## ✨ Key Features
- **Structured Ingestion:** Multi-format parser (PDF, DOCX, TXT) with page-level metadata retention.
- **Token-Aware Chunking:** Recursive splitting aligned with model tokenizers.
- **Batched Vector Storage:** Persistent ChromaDB integration with dynamic metadata filtering.
- **FastAPI Endpoints:** Non-blocking threadpool execution supporting standard JSON and SSE token streaming (`/rag/stream`).
- **Fully Grounded Answers:** Local LLM inference with zero data leakage.
