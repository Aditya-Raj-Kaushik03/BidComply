import logging
from typing import Union, List
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from procedures.app_config import config

router = APIRouter()
logger = logging.getLogger(__name__)

try:
    from procedures.app_utils.translator import translate_to_english
except ImportError as e:
    logger.error(f"Could not import translation module: {e}")

class TranslateRequest(BaseModel):
    text: Union[str, List[str]]
    source_lang: str = "auto"
    max_chars: int = Field(default=50000, ge=1, le=100000)

@router.post("/translate")
async def translate_text(request: TranslateRequest):
    """
    Translates text (or list of texts) from Arabic to English.
    Backend selector: config.TRANSLATION_BACKEND ('local' or 'openai').
    """
    # Input size guard (H6)
    text = request.text
    if isinstance(text, str) and len(text) > config.MAX_TRANSLATION_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"Text exceeds maximum allowed length of {config.MAX_TRANSLATION_CHARS} characters."
        )
    if isinstance(text, list):
        for chunk in text:
            if isinstance(chunk, str) and len(chunk) > config.MAX_TRANSLATION_CHARS:
                raise HTTPException(
                    status_code=422,
                    detail=f"A text chunk exceeds maximum allowed length of {config.MAX_TRANSLATION_CHARS} characters."
                )

    try:
        result = translate_to_english(request.text, source_lang=request.source_lang)
        return {"translated_text": result}
    except Exception as e:
        logger.error("Translation failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")
