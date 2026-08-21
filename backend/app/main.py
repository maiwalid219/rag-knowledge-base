import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import documents, rag
from app.services.embedding_service import get_embedding_model

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    Pre-loads heavy models into RAM/GPU during initial boot.
    """
    logger.info("Initializing RAG Knowledge Base services...")
    try:
        # Pre-warm embedding model to eliminate cold-start latency on first request
        get_embedding_model()
        logger.info("Embedding model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to pre-warm embedding model during startup: {e}")
    
    yield
    
    logger.info("Shutting down RAG Knowledge Base backend...")


app = FastAPI(
    title="RAG Knowledge Base API",
    description="Production-ready FastAPI backend for document ingestion, vector retrieval, and LLM question answering.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust to specific domains in production (e.g., ["http://localhost:3000"])
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API v1 Routers
app.include_router(documents.router, prefix="/api/v1")
app.include_router(rag.router, prefix="/api/v1")


@app.get("/", status_code=status.HTTP_200_OK, include_in_schema=False)
async def root():
    return {
        "message": "RAG Knowledge Base API is running.",
        "docs_url": "/docs",
        "version": "1.0.0",
    }


@app.get("/health", status_code=status.HTTP_200_OK, tags=["Health"])
async def health_check():
    return {"status": "healthy"}