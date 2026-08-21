import logging
import uuid
from typing import List, Union, Optional, Dict, Any
import chromadb
from chromadb.config import Settings

from app.services.chunking_service import TextChunk
from app.services.embedding_service import get_embedding_model

logger = logging.getLogger(__name__)

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "documents"
DEFAULT_BATCH_SIZE = 100

# Initialize Chroma Persistent Client safely
client = chromadb.PersistentClient(
    path=CHROMA_PATH,
    settings=Settings(anonymized_telemetry=False, allow_reset=True)
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}  # Explicitly configure cosine similarity distance
)


def add_documents(
    chunks: List[Union[TextChunk, str]],
    source: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE
) -> None:
    """
    Persists structured or raw text chunks and their embeddings into ChromaDB in batches.
    """
    if not chunks:
        logger.warning("add_documents called with an empty list of chunks.")
        return

    # Normalize input into standardized TextChunk objects
    structured_chunks: List[TextChunk] = []
    for idx, item in enumerate(chunks):
        if isinstance(item, TextChunk):
            structured_chunks.append(item)
        elif isinstance(item, str):
            structured_chunks.append(
                TextChunk(
                    text=item,
                    chunk_index=idx,
                    token_count=len(item.split()),
                    metadata={"source": source} if source else {}
                )
            )
        else:
            raise TypeError(f"Unsupported chunk type: {type(item).__name__}")

    # Extract raw text strings to calculate embeddings
    raw_texts = [c.text for c in structured_chunks]

    logger.info(f"Generating embeddings for {len(raw_texts)} chunks...")
    embedding_model = get_embedding_model()
    embeddings = embedding_model.embed_documents(raw_texts)

    # Process batch upserts to handle memory safely
    total_chunks = len(structured_chunks)
    for i in range(0, total_chunks, batch_size):
        batch_slice = slice(i, i + batch_size)
        
        batch_chunks = structured_chunks[batch_slice]
        batch_embeddings = embeddings[batch_slice]
        batch_texts = raw_texts[batch_slice]

        batch_ids = [
            f"{c.metadata.get('source', 'doc')}_{c.metadata.get('page_number', 1)}_{c.chunk_index}_{uuid.uuid4().hex[:6]}"
            for c in batch_chunks
        ]
        
        batch_metadatas = [c.metadata for c in batch_chunks]

        try:
            # Use upsert to safely insert or update existing records idempotently
            collection.upsert(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas
            )
            logger.info(f"Successfully upserted batch {i // batch_size + 1}/{(total_chunks + batch_size - 1) // batch_size}")
        except Exception as e:
            logger.error(f"Failed to upsert batch to ChromaDB: {e}")
            raise RuntimeError(f"Vector storage insertion failed: {e}") from e