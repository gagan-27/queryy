"""from __future__ import annotations

import logging
from typing import List

from config import EMBEDDING_MODEL

logger = logging.getLogger(__name__)


_model = None


def _get_model():
    
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            ) from exc
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully.")
    return _model


def get_embeddings(texts: List[str]) -> List[List[float]]:
    
    if not texts:
        return []

    try:
        model = _get_model()
        # encode() returns a numpy array; convert to list of lists
        embeddings = model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    except Exception as exc:
        logger.error("Embedding error: %s", exc)
        raise


def get_single_embedding(text: str) -> List[float]:
        
    results = get_embeddings([text])
    return results[0] if results else []
"""

from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)