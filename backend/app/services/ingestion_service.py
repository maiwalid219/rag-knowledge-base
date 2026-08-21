import logging
from typing import Dict, Any, List, Optional
from app.services.chunking_service import split_text, TextChunk
from app.services.document_service import ExtractedDocument
from app.services.vector_store_service import add_documents

logger = logging.getLogger(__name__)


def ingest_extracted_document(
    doc: ExtractedDocument,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Ingests an ExtractedDocument object by splitting each page, attaching rich metadata,
    and sending chunk batches to the vector store.
    """
    if not doc.pages:
        logger.warning(f"Document '{doc.filename}' contains no readable pages.")
        return {"filename": doc.filename, "status": "skipped", "number_of_chunks": 0}

    all_chunks: List[TextChunk] = []
    base_meta = extra_metadata or {}

    try:
        # Loop through structured pages to preserve page-level metadata
        for page in doc.pages:
            page_meta = {
                **base_meta,
                "source": doc.filename,
                "file_extension": doc.extension,
                "page_number": page.page_number,
            }

            # Split page text into token-aware structured chunks
            page_chunks = split_text(
                text=page.content,
                metadata=page_meta
            )
            all_chunks.extend(page_chunks)

        if not all_chunks:
            logger.warning(f"No chunks produced for document '{doc.filename}'.")
            return {"filename": doc.filename, "status": "empty", "number_of_chunks": 0}

        # Persist enriched chunks into vector storage
        add_documents(chunks=all_chunks)

        logger.info(f"Successfully ingested '{doc.filename}' with {len(all_chunks)} chunks.")
        
        return {
            "filename": doc.filename,
            "status": "success",
            "number_of_chunks": len(all_chunks),
            "pages_processed": len(doc.pages),
        }

    except Exception as e:
        logger.error(f"Failed to ingest document '{doc.filename}': {e}", exc_info=True)
        raise RuntimeError(f"Ingestion failed for {doc.filename}: {e}") from e


def ingest_raw_text(
    text: str,
    source: Optional[str] = "raw_text_input",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Fallback method to ingest direct string inputs with safety checks and rich metadata.
    """
    if not text or not text.strip():
        raise ValueError("Cannot ingest empty or whitespace-only text.")

    base_meta = {**(extra_metadata or {}), "source": source}

    try:
        chunks = split_text(text=text, metadata=base_meta)
        add_documents(chunks=chunks)

        return {
            "source": source,
            "status": "success",
            "number_of_chunks": len(chunks),
        }
    except Exception as e:
        logger.error(f"Failed to ingest raw text from source '{source}': {e}", exc_info=True)
        raise RuntimeError(f"Raw text ingestion failed: {e}") from e