# semantic_diff.py
import os
import re
import logging
import threading
import numpy as np
import faiss
import torch
from sentence_transformers import SentenceTransformer
import time

from procedures.app_config import config

logger = logging.getLogger(__name__)

# Resolve compute device from centralised config
_device = config.TORCH_DEVICE
logger.info("semantic_diff: using device '%s' for embeddings.", _device)

# ---------------------------------------------------------------------------
# Arabic Detection — delegates to unified language_utils via config threshold
# ---------------------------------------------------------------------------
_ARABIC_RE = re.compile(r'[\u0600-\u06FF]')


def _is_arabic(text: str) -> bool:
    """Return True if >ARABIC_RATIO_THRESHOLD of alphabetic characters are Arabic."""
    if not text:
        return False
    arabic_chars = len(_ARABIC_RE.findall(text))
    total_alpha = sum(1 for ch in text if ch.isalpha())
    if total_alpha == 0:
        return False
    return (arabic_chars / total_alpha) > config.ARABIC_RATIO_THRESHOLD


def _translate_if_needed(text):
    """
    If the text (or list of texts) is Arabic, translate it to English.
    Uses the unified translator from procedures.app_utils.translator.
    Falls back to the original text if translation fails.
    """
    if not text:
        return text

    try:
        from procedures.app_utils.translator import translate_to_english
        return translate_to_english(text, source_lang="auto")
    except Exception as e:
        logger.warning("Translation failed, using original text: %s", e)
        return text


# Global model cache — loaded once at startup, thread-safe initialization
_model = None
_model_lock = threading.Lock()  # Bug #26 fix: prevent double-load on concurrent first calls

def get_model():
    global _model
    if _model is None:
        with _model_lock:
            # Double-checked locking pattern
            if _model is None:
                logger.info(
                    "Loading local embedding model (%s) on device '%s'...",
                    config.EMBEDDING_MODEL, _device,
                )
                _model = SentenceTransformer(config.EMBEDDING_MODEL, device=_device)
    return _model

def get_embedding(text: str):
    """
    Get embedding for a text string using local SentenceTransformer.
    If the text is Arabic, it is first translated to English locally.
    Returns a list of floats, or None on failure.
    """
    try:
        # Translate Arabic -> English before embedding
        text = _translate_if_needed(text)

        model = get_model()
        # SentenceTransformer returns numpy array; device is set on the model
        emb = model.encode(text, convert_to_numpy=True)
        return emb.tolist()
    except Exception as e:
        # Bug #24 fix: return None instead of a random vector.
        # Callers must check for None; random embeddings silently corrupt ChromaDB.
        logger.error(f"Error generating embedding (returning None): {e}")
        return None

def get_embeddings(texts: list) -> list:
    """
    Get embeddings for a list of text strings using local SentenceTransformer.
    Batch translates Arabic -> English before embedding.
    """
    if not texts:
        return []
    try:
        # Batch translate Arabic -> English before embedding
        translated_texts = _translate_if_needed(texts)

        model = get_model()
        # SentenceTransformer handles lists intrinsically; batched GPU inference
        embs = model.encode(translated_texts, convert_to_numpy=True, batch_size=32)
        return embs.tolist()
    except Exception as e:
        logger.error("Error generating batch embeddings (returning empty list): %s", e)
        return []

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    # Ensure inputs are numpy arrays
    a = np.array(a)
    b = np.array(b)
    
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def compute_semantic_similarity(text1: str, text2: str) -> float:
    """Wrapper for backward compatibility with older comparison endpoints"""
    emb1 = get_embedding(text1)
    emb2 = get_embedding(text2)
    if not emb1 or not emb2:
        logger.warning("Cannot compute semantic similarity — empty embedding(s)")
        return 0.0
    return float(cosine_similarity(emb1, emb2))

# Small FAISS wrapper for storing embeddings and metadata lists
class SimpleFaissIndex:
    def __init__(self, dim):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # use inner product with normalized vectors
        self.ids = []
        self.metadatas = []

    def add(self, emb_vec, meta):
        # normalize vector for cosine similarity via inner product
        v = np.array(emb_vec, dtype='float32')
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        v = v.reshape(1, -1)
        self.index.add(v)
        self.metadatas.append(meta)
        self.ids.append(len(self.ids))

    def search(self, emb_vec, k=5):
        v = np.array(emb_vec, dtype='float32')
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        v = v.reshape(1, -1)
        
        # Handle case where index is empty
        if self.index.ntotal == 0:
            return []
            
        k = min(k, self.index.ntotal)
        scores, idxs = self.index.search(v, k)
        
        # scores are inner product = cosine
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1: continue
            results.append((score, self.metadatas[idx], idx))
        return results
