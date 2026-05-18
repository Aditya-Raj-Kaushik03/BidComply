"""
Unified Arabic-to-English Translation Utility.

Supports two routing modes specified by config.TRANSLATION_BACKEND:
  1. openai  — Uses Azure OpenAI / GPT-4
  2. local   — Uses local Helsinki-NLP (Opus-MT) model
"""

import os
import re
import logging
import torch
from functools import lru_cache
from typing import Union, List

from procedures.app_config import config

logger = logging.getLogger(__name__)

# Resolved once at import time from the centralized config
_TORCH_DEVICE: str = config.TORCH_DEVICE

# ---------------------------------------------------------------------------
# Language Detection
# ---------------------------------------------------------------------------
_ARABIC_RE = re.compile(r'[\u0600-\u06FF]')

def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "en"
    arabic_chars = len(_ARABIC_RE.findall(text))
    total_alpha = sum(1 for ch in text if ch.isalpha())
    if total_alpha == 0:
        return "en"
    ratio = arabic_chars / total_alpha
    return "ar" if ratio > config.ARABIC_RATIO_THRESHOLD else "en"

# ---------------------------------------------------------------------------
# OpenAI Azure Translation Backend
# ---------------------------------------------------------------------------
def _get_openai_client():
    from openai import AzureOpenAI
    
    endpoint = config.AZURE_OPENAI_ENDPOINT
    key = config.AZURE_OPENAI_KEY
    api_version = config.AZURE_OPENAI_API_VERSION
    
    if not endpoint or not key:
        raise ValueError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_KEY are required for 'openai' translation backend.")
        
    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=key,
        api_version=api_version,
    )
    return client, config.AZURE_GPT_DEPLOYMENT

def _translate_openai(text: str) -> str:
    client, model = _get_openai_client()
    system_prompt = (
        "You are a professional translator. Translate the following text "
        "from Arabic to English. Preserve the original meaning, structure, "
        "and technical terminology as accurately as possible. "
        "Return ONLY the translated text, nothing else."
    )
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        temperature=0.1,
        max_tokens=4096,
    )
    return response.choices[0].message.content.strip()

# ---------------------------------------------------------------------------
# Local Translation Backend
# ---------------------------------------------------------------------------
_MODEL_NAME = "Helsinki-NLP/opus-mt-ar-en"
_tokenizer = None
_local_model = None
import threading
_model_lock = threading.Lock()

def _get_local_model():
    global _tokenizer, _local_model
    if _tokenizer is None or _local_model is None:
        with _model_lock:
            if _tokenizer is None or _local_model is None:
                logger.info(f"Loading local translation model: {_MODEL_NAME}...")
                from transformers import MarianMTModel, MarianTokenizer
                _tokenizer = MarianTokenizer.from_pretrained(_MODEL_NAME, revision="refs/pr/8")
                _local_model = MarianMTModel.from_pretrained(_MODEL_NAME, revision="refs/pr/8")
                if _TORCH_DEVICE == "cuda":
                    _local_model = _local_model.to("cuda")
                    logger.info("Helsinki-NLP translation model loaded on GPU (cuda).")
                else:
                    logger.info("Helsinki-NLP translation model loaded on CPU.")
    return _tokenizer, _local_model

@lru_cache(maxsize=1000)
def _translate_local(text: str) -> str:
    tokenizer, model = _get_local_model()
    batch = tokenizer([text], return_tensors="pt", padding=True, truncation=True).to(_TORCH_DEVICE)
    generated_ids = model.generate(**batch)
    return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def translate_to_english(text: Union[str, List[str]], source_lang: str = "auto") -> Union[str, List[str]]:
    """
    Translates Arabic text to English using the backend selected in config.
    """
    if not text:
        return text

    # Handle batch lists
    if isinstance(text, list):
        results = [None] * len(text)
        for i, chunk in enumerate(text):
            if not chunk or not chunk.strip():
                results[i] = chunk
                continue
            
            lang = detect_language(chunk) if source_lang == "auto" else source_lang
            if lang == "en":
                results[i] = chunk
            else:
                if config.TRANSLATION_BACKEND == "openai":
                    results[i] = _translate_openai(chunk)
                else:
                    results[i] = _translate_local(chunk)
        return results

    # Handle single string
    if source_lang == "auto":
        source_lang = detect_language(text)

    if source_lang == "en":
        return text

    if config.TRANSLATION_BACKEND == "openai":
        return _translate_openai(text)
    return _translate_local(text)
