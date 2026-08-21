import os
import logging
from typing import Optional
import torch
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Global singleton instance to avoid re-instantiating model weights across pipeline calls
_embedding_instance: Optional[HuggingFaceEmbeddings] = None


def resolve_device() -> str:
    """Automatically select the optimal available computing device."""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_embedding_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: Optional[str] = None,
    normalize_embeddings: bool = True,
) -> HuggingFaceEmbeddings:
    """
    Returns a cached HuggingFaceEmbeddings model instance configured with 
    hardware acceleration and unit-length normalized vectors.
    """
    global _embedding_instance

    if _embedding_instance is None:
        target_device = device or resolve_device()
        logger.info(f"Initializing embedding model '{model_name}' on device '{target_device}'")

        model_kwargs = {"device": target_device}
        encode_kwargs = {"normalize_embeddings": normalize_embeddings}

        _embedding_instance = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
            cache_folder=os.getenv("TRANSFORMERS_CACHE", None),
        )

    return _embedding_instance
