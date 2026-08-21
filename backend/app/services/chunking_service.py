import logging
from dataclasses import dataclass, field
from typing import List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 20
DEFAULT_ENCODING_NAME = "cl100k_base"


@dataclass
class TextChunk:
    text: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING_NAME,
    separators: Optional[List[str]] = None,
    metadata: Optional[dict] = None,
) -> List[TextChunk]:
    """Split text into overlapping chunks using LangChain's native tiktoken encoder splitter."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap ({chunk_overlap}) must be >= 0 and < chunk_size ({chunk_size})")

    if not text.strip():
        logger.warning("split_text called with empty or whitespace-only text")
        return []

    default_separators = ["\n\n", "\n", ". ", "! ", "? ", ";", " ", ""]

    # Uses native LangChain tiktoken constructor
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=encoding_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators or default_separators,
    )

    raw_chunks = splitter.split_text(text)
    base_metadata = metadata or {}

    return [
        TextChunk(
            text=chunk_str,
            chunk_index=idx,
            metadata={**base_metadata, "chunk_index": idx, "total_chunks": len(raw_chunks)},
        )
        for idx, chunk_str in enumerate(raw_chunks)
    ]