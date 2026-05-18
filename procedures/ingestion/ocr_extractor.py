"""
OCR Extraction — Hybrid Engine
================================
Priority:
  1. Azure Document Intelligence  (cloud, highest accuracy, handles scanned + digital)
  2. PyMuPDF native text          (fast, zero-cost, perfect for digital PDFs)
  3. EasyOCR                      (local fallback for scanned pages, no Tesseract required)
"""

import os
import logging
import tempfile
import concurrent.futures

import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image

from procedures.app_config import config

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
DPI           = 150      # 150 dpi — sufficient for printed text, fast to render
LANGUAGE      = "eng"    # kept for backward-compat imports
OCR_CONFIG    = "--oem 3 --psm 6"
SCAN_THRESHOLD = 40      # chars below this → page is treated as scanned
MAX_OCR_WORKERS = 4

# ── Optional Tesseract (only used if installed; not required) ─────────────────
_TESSERACT_AVAILABLE = False
try:
    import pytesseract
    _tesseract_cmd = os.environ.get(
        "TESSERACT_PATH",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )
    if os.name == "nt" and os.path.exists(_tesseract_cmd):
        pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
    # Quick smoke-test
    pytesseract.get_tesseract_version()
    _TESSERACT_AVAILABLE = True
    logger.info("Tesseract is available and will be used as secondary local OCR.")
except Exception:
    logger.info("Tesseract not found — EasyOCR will be used as local OCR fallback.")

# ── Optional EasyOCR (lazy-loaded to avoid slow startup) ─────────────────────
_easyocr_reader = None

def _get_easyocr_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        try:
            import easyocr
            langs = getattr(config, "OCR_LANGUAGES", ["en"])
            _easyocr_reader = easyocr.Reader(langs, gpu=False)
            logger.info("EasyOCR reader initialized.")
        except Exception as e:
            logger.warning(f"EasyOCR unavailable: {e}")
    return _easyocr_reader


# ── Image Preprocessing ────────────────────────────────────────────────────────
def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image → denoised binary NumPy array for OCR."""
    img_np = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15, 8,
    )
    return binary


# ── Azure OCR ─────────────────────────────────────────────────────────────────
def run_ocr_azure(file_bytes: bytes) -> str | None:
    """
    Send bytes to Azure Document Intelligence (prebuilt-read).
    Returns extracted text string, or None on failure.
    Uses a proper temp file (no race conditions).
    """
    endpoint = getattr(config, "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT", None)
    key      = getattr(config, "AZURE_DOCUMENT_INTELLIGENCE_KEY", None)

    if not endpoint or not key:
        logger.debug("Azure Document Intelligence not configured — skipping cloud OCR.")
        return None

    # Write bytes to a proper temp file; auto-cleaned on exit
    tmp = None
    try:
        from azure.core.credentials import AzureKeyCredential
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.ai.documentintelligence.models import AnalyzeDocumentRequest

        client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(key),
        )

        # Use BytesIO-equivalent: pass bytes directly to avoid temp file issues
        poller = client.begin_analyze_document(
            "prebuilt-read",
            AnalyzeDocumentRequest(bytes_source=file_bytes),
        )
        result = poller.result()
        text = result.content or ""
        logger.info(f"Azure OCR extracted {len(text)} chars.")
        return text if text.strip() else None

    except Exception as e:
        logger.warning(f"Azure OCR failed: {e}. Falling back to local engine.")
        return None


# ── PyMuPDF Page Renderer ──────────────────────────────────────────────────────
def _render_page_to_pil(pdf_bytes: bytes, page_index: int) -> Image.Image:
    doc  = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = doc[page_index]
    mat  = fitz.Matrix(DPI / 72, DPI / 72)
    pix  = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
    doc.close()
    return Image.frombytes("L", [pix.width, pix.height], pix.samples)


# ── Local Page OCR (EasyOCR → Tesseract fallback) ────────────────────────────
def _ocr_single_page_local(pdf_bytes: bytes, page_index: int) -> dict:
    """
    OCR a single PDF page locally.
    Tries EasyOCR first (no system install needed), then Tesseract if available.
    Returns a dictionary with text, confidence, and status.
    """
    result = {"text": "", "ocr_confidence": None, "status": "ok"}
    try:
        pil = _render_page_to_pil(pdf_bytes, page_index)

        # Try EasyOCR (preferred local engine)
        reader = _get_easyocr_reader()
        if reader is not None:
            img_np = np.array(pil)
            results = reader.readtext(img_np, detail=1, paragraph=True)
            text_parts = [r[1] for r in results]
            confidences = [r[2] * 100 for r in results] # EasyOCR returns 0-1
            
            text = "\n".join(text_parts).strip()
            if text:
                avg_conf = sum(confidences) / len(confidences) if confidences else None
                result["text"] = text
                result["ocr_confidence"] = avg_conf
                result["status"] = "ok" if (avg_conf is None or avg_conf >= 70) else "low_confidence"
                return result

        # Fallback: Tesseract (only if installed)
        if _TESSERACT_AVAILABLE:
            import pytesseract as _tess
            processed = preprocess_image(pil)
            
            # Ported from Aditya's logic: Get detailed data for confidence
            ocr_data = _tess.image_to_data(processed, output_type=_tess.Output.DICT, config=OCR_CONFIG)
            confidences = [int(conf) for conf, txt in zip(ocr_data['conf'], ocr_data['text']) if txt.strip() and conf != '-1']
            
            text = _tess.image_to_string(processed, lang=LANGUAGE, config=OCR_CONFIG).strip()
            if text:
                avg_conf = sum(confidences) / len(confidences) if confidences else None
                result["text"] = text
                result["ocr_confidence"] = avg_conf
                result["status"] = "ok" if (avg_conf is None or avg_conf >= 70) else "low_confidence"
                return result

    except Exception as e:
        logger.error(f"Local OCR failed on page {page_index + 1}: {e}")

    return result



def _ocr_single_page(args: tuple) -> tuple[int, dict]:
    """Worker-pool compatible wrapper for `_ocr_single_page_local`."""
    pdf_bytes, page_index = args
    return page_index, _ocr_single_page_local(pdf_bytes, page_index)


# ── Main Entry Point ───────────────────────────────────────────────────────────
def run_ocr_on_bytes(file_bytes: bytes, use_azure: bool = True) -> str:
    """
    Extract text from PDF bytes using the hybrid pipeline:
      1. Azure Document Intelligence  (if configured and use_azure=True)
      2. PyMuPDF native text          (instant; works for digital PDFs)
      3. EasyOCR / Tesseract          (for scanned pages only)
    
    NOTE: Returns text ONLY for backward compatibility with worker.py main flow.
    """
    res = run_ocr_on_bytes_full_meta(file_bytes, use_azure)
    return res["text"]


def run_ocr_on_bytes_full_meta(file_bytes: bytes, use_azure: bool = True) -> dict:
    """
    Same as run_ocr_on_bytes, but returns a dictionary with full metadata:
    {
       "text": str,
       "pages": [{"page_no": int, "text": str, "ocr_confidence": float, "status": str}]
    }
    """
    # ── Step 1: Azure ────────────────────────────────────────────────────────
    if use_azure:
        azure_text = run_ocr_azure(file_bytes)
        if azure_text:
            # Bug #19 fix: populate per-page metadata from Azure's result.pages
            # so downstream code gets confidence data even on the Azure path.
            pages_meta = []
            try:
                from azure.core.credentials import AzureKeyCredential
                from azure.ai.documentintelligence import DocumentIntelligenceClient
                from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
                from procedures.app_config import config as _cfg
                _client = DocumentIntelligenceClient(
                    endpoint=_cfg.AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT,
                    credential=AzureKeyCredential(_cfg.AZURE_DOCUMENT_INTELLIGENCE_KEY),
                )
                _poller = _client.begin_analyze_document(
                    "prebuilt-read",
                    AnalyzeDocumentRequest(bytes_source=file_bytes),
                )
                _result = _poller.result()
                if _result.pages:
                    for i, p in enumerate(_result.pages):
                        page_text = " ".join(
                            line.content for line in (p.lines or [])
                        )
                        pages_meta.append({
                            "page_no": i + 1,
                            "text": page_text,
                            "ocr_confidence": None,  # Azure DI does not expose per-page score in prebuilt-read
                            "status": "ok",
                        })
            except Exception as _e:
                logger.debug(f"Could not build per-page Azure metadata: {_e}")
            return {"text": azure_text, "pages": pages_meta}

    # ── Step 2: PyMuPDF native extraction ────────────────────────────────────
    try:
        doc          = fitz.open(stream=file_bytes, filetype="pdf")
        native_texts = [page.get_text().strip() for page in doc]
        doc.close()
    except Exception as e:
        logger.error(f"PyMuPDF open failed: {e}")
        return {"text": "", "pages": []}

    # If all pages have enough native text, return immediately (fastest path)
    scanned_indices = [i for i, t in enumerate(native_texts) if len(t) < SCAN_THRESHOLD]
    if not scanned_indices:
        text = "\n\n".join(native_texts).strip()
        pages = [{"page_no": i+1, "text": t, "ocr_confidence": 100.0, "status": "ok"} for i, t in enumerate(native_texts)]
        return {"text": text, "pages": pages}

    # ── Step 3: Local OCR for scanned pages only ──────────────────────────────
    ocr_results: dict[int, dict] = {}
    args_list = [(file_bytes, i) for i in scanned_indices]
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_OCR_WORKERS) as executor:
        for page_idx, ocr_dict in executor.map(_ocr_single_page, args_list):
            ocr_results[page_idx] = ocr_dict

    final_pages = []
    for i, native in enumerate(native_texts):
        if i in ocr_results:
            d = ocr_results[i]
            final_pages.append({"page_no": i+1, **d})
        else:
            final_pages.append({"page_no": i+1, "text": native, "ocr_confidence": 100.0, "status": "ok"})

    final_text = "\n\n".join(p["text"] for p in final_pages if p["text"]).strip()
    return {"text": final_text, "pages": final_pages}
