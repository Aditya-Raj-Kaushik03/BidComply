"""
BidComply Worker — Ultra-Fast Document Processing Pipeline
=========================================================
Changes vs. original:
- File content saved to disk at upload time; no Azure required for extraction
- Parallel page processing via ThreadPoolExecutor
- Parallel OCR (via extractor_ocr) for scanned pages only
- ObjectId / str type safety fixed throughout
- Emoji removed from prints (Windows cp1252 console safe)
- Graceful local-file fallback when Azure not configured
- Parallel chunk embedding generation
"""

import io
import sys
import os
import time
import uuid
import logging
import traceback
import tempfile
import threading
import concurrent.futures
from datetime import datetime, timezone
from typing import Optional
from pymongo import MongoClient  # type: ignore
from bson import ObjectId        # type: ignore

# Force UTF-8 on Windows console
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bidcomply.worker")

import fitz  # PyMuPDF  # type: ignore
from docx import Document  # type: ignore
import openpyxl  # type: ignore
from pptx import Presentation  # type: ignore

from procedures.app_config.config import (  # type: ignore
    MONGO_URI, DATABASE_NAME, COLLECTION_NAME,
    AZURE_CONNECTION_STRING, BLOB_CONTAINER_NAME,
    MONGO_TIMEOUT_MS
)
from procedures.app_utils.helper import normalize_text, extract_entities, build_sections  # type: ignore
from procedures.ingestion.ocr_extractor import run_ocr_on_bytes  # noqa: F401  # type: ignore
from procedures.classification.page_classifier import classify_page_text, classify_pages  # type: ignore
from procedures.table_processing.table_extractor import process_table_extraction  # type: ignore
from procedures.table_processing.table_normalizer import normalize_table_data  # type: ignore
from procedures.table_processing.table_reconciliation import reconcile_table_data  # type: ignore
from procedures.image_processing.image_analyzer import ImageHandler  # type: ignore
from procedures.chunking.document_chunker import TextHandler  # type: ignore
from procedures.difference_detection.syntactic_diff import syntactic_scores  # type: ignore
from procedures.difference_detection.semantic_diff import compute_semantic_similarity  # type: ignore
from procedures.difference_detection.hybrid_scorer import combine_scores  # type: ignore
from procedures.certificate_validation.metadata_validator import get_document_metadata  # type: ignore
from procedures.certificate_validation.certificate_validator import validate_certificate  # type: ignore
from procedures.app_utils.queue_manager import SQLiteTaskQueue  # type: ignore

# ─── AI Services (loaded once at startup) ─────────────────────────────────
text_handler = TextHandler()
image_handler = ImageHandler(
    storage_path="generated/images",
    processed_path="generated/processed"
)

os.makedirs("generated/temp", exist_ok=True)
os.makedirs("generated/images", exist_ok=True)
os.makedirs("generated/processed", exist_ok=True)

# ─── MongoDB (lazy — shared with database.py) ──────────────────────────────
# The actual MongoClient is created in a background daemon thread (see
# database.py).  Worker code must retrieve the live handle at call time by
# calling _get_db() / _get_documents_collection() rather than caching at
# import time, so the module never blocks uvicorn startup on SRV DNS.
from procedures.app_repositories.database import (  # type: ignore  # noqa: E402
    get_db as _get_db,
    get_documents_collection as _get_documents_collection,
    _mongo_ready,
)

def _db():
    """Return the live pymongo database handle (or None if unavailable)."""
    return _get_db()

def _col():
    """Return the live documents collection handle (or None if unavailable)."""
    return _get_documents_collection()

# Dummy module-level names so existing code that does `from worker import db`
# still works during test/import time.  Real callers inside this module MUST
# use _db() / _col() at call time (not cached references).
db = None
documents_collection = None

print("[INFO] Worker: MongoDB init deferred to background thread (see database.py).")

# ─── Azure Blob ────────────────────────────────────────────────────────────
from procedures.app_storage.blob_manager import container_client  # type: ignore

# ─── Module-level Bounded Thread Pool (A1 fix) ───────────────────────────
# Replaces per-call ThreadPoolExecutor() contexts so the total OS thread count
# is bounded to WORKER_THREAD_POOL_SIZE regardless of document complexity.
# Shared across: page processing, image analysis, DOCX/PPTX image extraction,
# and embedding generation.
_POOL_SIZE = int(os.environ.get("WORKER_THREAD_POOL_SIZE", "8"))
_WORKER_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=_POOL_SIZE,
    thread_name_prefix="bidcomply-worker",
)

# ─── Document Concurrency Semaphore (A2 fix) ──────────────────────────────
# Prevents multiple simultaneous large documents from saturating _WORKER_POOL.
_MAX_CONCURRENT_DOCS = int(os.environ.get("MAX_CONCURRENT_DOCS", "2"))
_doc_semaphore = threading.Semaphore(_MAX_CONCURRENT_DOCS)


def _get_file_bytes(doc: dict) -> bytes:
    """
    Retrieve file bytes from Azure Blob Storage.
    Azure is the sole source of truth. Raises if unavailable.

    Bug #2 fix: A hard 5-minute timeout prevents the worker thread from
    hanging forever on slow/failed Azure network connections.
    """
    doc_id = str(doc["_id"])

    if not container_client:
        raise FileNotFoundError(
            f"Azure Blob is not configured. Cannot retrieve file for doc {doc_id}. "
            "Set AZURE_CONNECTION_STRING in .env."
        )

    blob_name = doc.get("blobName")
    if not blob_name:
        raise FileNotFoundError(
            f"Doc {doc_id} has no blobName in MongoDB. Was the file uploaded via the API?"
        )

    try:
        blob_client = container_client.get_blob_client(blob_name)
        # Bug #2: enforce a hard download timeout so the worker never hangs.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _ex:
            _fut = _ex.submit(blob_client.download_blob().readall)
            data = _fut.result(timeout=300)  # 5-minute hard limit
        print(f"[INFO] File {doc_id} fetched from Azure Blob: {blob_name}")
        return data
    except concurrent.futures.TimeoutError:
        raise FileNotFoundError(
            f"Azure Blob download timed out after 300s for doc {doc_id} (blob: {blob_name})"
        )
    except Exception as e:
        raise FileNotFoundError(
            f"Azure Blob download failed for doc {doc_id} (blob: {blob_name}): {e}"
        ) from e

# ─── Per-Page Processing (runs in thread pool) ────────────────────────────
def _process_single_page(args: tuple) -> dict:
    """
    Process one PDF page using standardized hybrid engines.
    """
    doc_stream, page_index, _, temp_pdf_path = args
    page_number = page_index + 1
    result = {"pageNumber": page_number, "text": "", "label": "unknown",
              "confidence": 0.0, "tables": []}
    try:
        # 1. Standardized OCR (Azure -> local PyMuPDF fallback)
        # For single page, we can use the bytes-based extractor
        from procedures.ingestion.ocr_extractor import run_ocr_on_bytes  # type: ignore
        
        # We need a truncated stream for just this page if using local fallback inside run_ocr_on_bytes, 
        # but run_ocr_on_bytes handles full docs. 
        # For per-page efficiency, we'll extract text natively first.
        doc = fitz.open(stream=doc_stream, filetype="pdf")
        page = doc[page_index]
        text = page.get_text().strip()
        doc.close()

        if len(text) < 40:
            # Re-run OCR only for this specific page bytes to be fast
            # We'll render this page as a 1-page PDF for the standardized extractor
            from procedures.ingestion.ocr_extractor import run_ocr_on_bytes_full_meta  # type: ignore
            temp_doc = fitz.open()
            temp_doc.insert_pdf(fitz.open(stream=doc_stream, filetype="pdf"), from_page=page_index, to_page=page_index)
            ocr_res = run_ocr_on_bytes_full_meta(temp_doc.write())
            temp_doc.close()
            
            text = ocr_res["text"]
            # Store OCR metadata if available (for the single page we just processed)
            if ocr_res.get("pages"):
                p_meta = ocr_res["pages"][0]
                result["ocrConfidence"] = p_meta.get("ocr_confidence")
                result["ocrStatus"] = p_meta.get("status")

        label, confidence = classify_page_text(text)
        result.update({"text": text, "label": label, "confidence": confidence})

        if label == "certificate":
            result["certificateData"] = validate_certificate(text)

        # 2. Standardized Table Extraction (Azure -> PyMuPDF -> EasyOCR)
        if label in ("commercial", "technical"):
            table_result = process_table_extraction({
                "page_no": page_number,
                "pdf_path": temp_pdf_path,
                "label": label,
                "use_azure": True # Leverages your Azure key
            })
            
            for tab_meta in table_result.get("tables", []):
                raw_rows = tab_meta.get("rows", [])
                if not raw_rows: continue
                
                table_id = tab_meta.get("table_id", str(uuid.uuid4()))
                # Normalize currency/units
                norm = normalize_table_data({"table_id": table_id, "rows": raw_rows})
                normalized_rows = norm.get("normalized_rows", [])
                
                recon = {}
                if label == "commercial":
                    # Reconcile line items vs totals
                    recon = reconcile_table_data(
                        {"table_id": table_id, "normalized_rows": normalized_rows}
                    )
                
                result["tables"].append({  # type: ignore
                    "tableId": table_id,
                    "pageNumber": page_number,
                    "rows": raw_rows,
                    "columns": list(raw_rows[0].keys()) if raw_rows else [],
                    "normalizedValues": normalized_rows,
                    "detectedTotal": recon.get("declared_total"),
                    "computedTotal": recon.get("computed_sum"),
                    "mismatchFlag": recon.get("mismatchFlag", False) if label == "commercial" else False,
                    "reconciliationStatus": recon.get("status", "undetermined"),
                    "extractionMethod": tab_meta.get("method", "unknown")
                })

    except Exception as e:
        # Bug #15 fix: store exception in result instead of silently discarding
        logger.error(f"Page {page_number} processing error: {e}")
        result["error"] = str(e)
        result["status"] = "failed"

    return result


def _process_single_image(img_meta, doc_id: str):
    """Runs chart detection + analysis + blob upload for one image."""
    chart_res = image_handler.detect_chart(img_meta.image_path, img_meta.image_id)
    analysis_res = image_handler.analyze_image(img_meta.image_path, img_meta.image_id)
    blob_url = None
    if container_client:
        try:
            blob_name = f"images/{doc_id}/{img_meta.image_id}.png"
            bc = container_client.get_blob_client(blob_name)
            with open(img_meta.image_path, "rb") as data:
                bc.upload_blob(data, overwrite=True)
            blob_url = bc.url
        except Exception as e:
            print(f"[WARN] Image blob upload failed: {e}")
    return {
        "imageId": img_meta.image_id,
        "pageNumber": img_meta.page_number,
        "path": img_meta.image_path,
        "blobUrl": blob_url,
        "isChart": chart_res.is_chart,
        "detectedObjects": analysis_res.detected_objects,
        "ocrDetectedText": analysis_res.text,
        "ocrConfidenceScore": analysis_res.confidence_score,
        "caption": analysis_res.caption,
    }


# ─── PDF Extraction (parallelised) ────────────────────────────────────────
def extract_pdf_and_tables(buffer: bytes, doc_id: str, temp_pdf_path: str, temp_dir: str) -> dict:
    """
    Fast PDF extraction:
    - Images extracted from the saved temp file
    - Pages processed in parallel via ThreadPoolExecutor
    - OCR only for scanned pages (inside each worker thread)
    """
    full_text_parts = []
    pages_data = []
    tables_data = []
    images_metadata = []

    # ── Launch image extraction + analysis in background ──────────────
    # Uses the shared _WORKER_POOL (A1 fix) instead of a per-call executor.
    image_futures = []
    try:
        extracted_images = image_handler.extract_images(doc_id, temp_pdf_path, temp_dir)
        image_futures = [
            _WORKER_POOL.submit(_process_single_image, img_meta, doc_id)  # type: ignore
            for img_meta in extracted_images
        ]
    except Exception as e:
        print(f"[WARN] Image extraction skipped: {e}")

    # ── Parallel page processing using shared pool ─────────────────────
    doc_check = fitz.open(stream=buffer, filetype="pdf")
    total_pages = len(doc_check)
    doc_check.close()

    poppler_path = os.environ.get("POPPLER_PATH")
    args_list = [(buffer, i, poppler_path, temp_pdf_path) for i in range(total_pages)]

    page_results = [None] * total_pages
    # A1: use shared bounded pool; cap workers to total_pages to avoid idle futures
    page_futures = [
        (_WORKER_POOL.submit(_process_single_page, args), idx)
        for idx, args in enumerate(args_list)
    ]
    for fut, idx in page_futures:
        try:
            page_results[idx] = fut.result()
        except Exception as e:
            print(f"[WARN] Page {idx+1} processing failed: {e}")

    for pr in page_results:
        if pr:
            full_text_parts.append(pr["text"])
            tables_data.extend(pr.pop("tables", []))
            pages_data.append(pr)

    # ── Collect image analysis results ─────────────────────────────────
    for fut in concurrent.futures.as_completed(image_futures):
        try:
            images_metadata.append(fut.result())
        except Exception as e:
            print(f"[WARN] Image analysis failed: {e}")
    # Note: _WORKER_POOL is long-lived and shared; do NOT call shutdown() here.
    return {
        "raw_text": "\n\n".join(full_text_parts).strip(),
        "pages": pages_data,
        "tables": tables_data,
        "images": images_metadata,
    }


# ─── Non-PDF Image Extractors ──────────────────────────────────────────────

def _process_extracted_image(img_bytes: bytes, ext: str, doc_id: str, page_number: int,
                              img_index: int, temp_dir: str) -> Optional[dict]:
    """
    Saves raw image bytes to temporary storage and runs unified processing.
    """
    if len(img_bytes) < 2048:  # skip tiny icons / bullets
        return None
    
    image_id = str(uuid.uuid4())
    save_dir = os.path.join(temp_dir, doc_id, str(page_number))
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"image_{page_number - 1}_{img_index}.{ext}")
    
    with open(save_path, "wb") as fh:
        fh.write(img_bytes)

    from collections import namedtuple
    ImgMeta = namedtuple("ImgMeta", ["image_path", "image_id", "page_number"])
    img_meta = ImgMeta(image_path=save_path, image_id=image_id, page_number=page_number)
    
    return _process_single_image(img_meta, doc_id)


def _extract_images_from_docx(buffer: bytes, doc_id: str, temp_dir: str) -> list:
    """Extract embedded images from a DOCX file in parallel."""
    results = []
    try:
        document = Document(io.BytesIO(buffer))
        img_tasks = []
        # A1: submit to shared bounded pool (not a context manager — pool is long-lived)
        img_index = 0
        for shape in document.inline_shapes:
            rId = None
            try:
                image_part = shape._inline.graphic.graphicData.pic.blipFill.blip
                rId = image_part.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
                if not rId:
                    continue
                image_bytes = document.part.related_parts[rId].blob
                ext = document.part.related_parts[rId].content_type.split("/")[-1]
                ext = ext if ext in ("png", "jpeg", "jpg", "gif", "bmp", "tiff") else "png"
                img_tasks.append(_WORKER_POOL.submit(_process_extracted_image, image_bytes, ext, doc_id, 1, img_index, temp_dir))
                img_index += 1
            except Exception as e:
                logger.warning("Skipping DOCX inline shape (rId=%s): %s", rId, e)
                continue
        for fut in concurrent.futures.as_completed(img_tasks):
            res = fut.result()
            if res:
                results.append(res)
    except Exception as e:
        logger.error("DOCX image extraction failed: %s", e)
    return results


def _extract_images_from_pptx(buffer: bytes, doc_id: str, temp_dir: str) -> list:
    """Extract images from every picture shape across all PPTX slides in parallel."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE # type: ignore
    results = []
    try:
        prs = Presentation(io.BytesIO(buffer))
        img_tasks = []
        # A1: submit to shared bounded pool
        for slide_idx, slide in enumerate(prs.slides):
            for img_index, shape in enumerate(slide.shapes):
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                    try:
                        image_bytes = shape.image.blob
                        ext = shape.image.ext if hasattr(shape.image, "ext") else "png"
                        img_tasks.append(_WORKER_POOL.submit(_process_extracted_image, image_bytes, ext, doc_id, slide_idx + 1, img_index, temp_dir))
                    except Exception:
                        continue
        for fut in concurrent.futures.as_completed(img_tasks):
            res = fut.result()
            if res: results.append(res)
    except Exception as e:
        logger.error(f"PPTX image extraction failed: {e}")
    return results


def _build_classification_pages(sections: list) -> list:
    """
    Build synthetic {page_no, text} page objects from extracted sections so
    classify_pages() can label non-PDF content (DOCX / PPTX / XLSX / TXT)
    the same way it labels real PDF pages.

    Each section becomes one synthetic 'page'. For PPTX, 'pageNumber' from
    the section (if present) is used as-is; otherwise, we assign 1-based
    sequential numbers.
    """
    pages = []
    for idx, sec in enumerate(sections):
        text = sec.get("content", "").strip()
        if not text:
            continue
        page_no = sec.get("pageNumber", idx + 1)  # PPTX slide_idx available? use it
        pages.append({"page_no": page_no, "text": text})
    return pages


# ─── Office Document Extractors ────────────────────────────────────────────
def extract_docx(buffer: bytes):
    """Returns (raw_text: str, tables: list)"""
    document = Document(io.BytesIO(buffer))
    parts = []
    structured_tables = []

    for p in document.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())

    for tbl_idx, table in enumerate(document.tables):
        tbl_text = "\n[Table]\n"
        columns = []
        rows = []
        for row_idx, row in enumerate(table.rows):
            # Bug #6 fix: deduplicate merged cells by XML node identity.
            # python-docx repeats the same cell object for merged columns;
            # without deduplication the column mapping is wrong.
            seen_tc: set = set()
            deduped_cells = []
            for c in row.cells:
                tc_id = id(c._tc)
                if tc_id not in seen_tc:
                    seen_tc.add(tc_id)
                    deduped_cells.append(c.text.strip().replace("\n", " "))
            cells = deduped_cells

            non_empty = [c for c in cells if c]
            if not non_empty:
                continue
            if row_idx == 0:
                columns = cells  # treat first row as header
            else:
                row_dict = {}
                for j, cell in enumerate(cells):
                    col_name = columns[j] if j < len(columns) and columns[j] else f"col_{j}"  # type: ignore
                    row_dict[col_name] = cell
                rows.append(row_dict)
            tbl_text += " | ".join(non_empty) + "\n"
        parts.append(tbl_text)
        if columns or rows:
            structured_tables.append({
                "table_id": f"table_{tbl_idx}",
                "page_number": 1,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "source": "docx",
            })

    return "\n\n".join(parts), structured_tables



def extract_xlsx(buffer: bytes):
    """Returns (raw_text: str, tables: list)"""
    wb = openpyxl.load_workbook(io.BytesIO(buffer), data_only=True)
    blocks = []
    structured_tables = []

    for sheet_idx, sheet in enumerate(wb.worksheets):
        lines = [f"--- Sheet: {sheet.title} ---"]
        headers = []
        rows = []
        for i, row in enumerate(sheet.iter_rows(values_only=True)):
            if all(c is None for c in row):
                continue
            if i == 0:
                headers = [str(c).strip() if c is not None else f"Col_{j}" for j, c in enumerate(row)]
                continue
            row_dict = {}
            row_parts = []
            for j, cell in enumerate(row):
                col = headers[j] if j < len(headers) else f"Col_{j}"  # type: ignore
                val = str(cell).strip() if cell is not None else ""
                row_dict[col] = val
                if val:
                    row_parts.append(f"{col}: {val}")
            if row_parts:
                lines.append(" | ".join(row_parts))
                rows.append(row_dict)
        blocks.append("\n".join(lines))
        if headers or rows:
            structured_tables.append({
                "table_id": f"sheet_{sheet_idx}_{sheet.title}",
                "page_number": sheet_idx + 1,
                "columns": headers,
                "rows": rows,
                "row_count": len(rows),
                "source": "xlsx",
            })

    return "\n\n".join(blocks), structured_tables



def extract_pptx(buffer: bytes):
    """Returns (raw_text: str, tables: list)"""
    prs = Presentation(io.BytesIO(buffer))
    parts = []
    structured_tables = []
    tbl_global_idx = 0

    for slide_idx, slide in enumerate(prs.slides):
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():  # type: ignore
                parts.append(shape.text.strip())               # type: ignore
            if shape.has_table:                                # type: ignore
                tbl_text = "\n[Table]\n"
                columns = []
                rows = []
                for row_idx, row in enumerate(shape.table.rows):  # type: ignore
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    non_empty = [c for c in cells if c]
                    if not non_empty:
                        continue
                    if row_idx == 0:
                        columns = cells
                    else:
                        row_dict = {}
                        for j, cell in enumerate(cells):
                            col_name = columns[j] if j < len(columns) and columns[j] else f"col_{j}"  # type: ignore
                            row_dict[col_name] = cell
                        rows.append(row_dict)
                    tbl_text += " | ".join(non_empty) + "\n"
                parts.append(tbl_text)
                structured_tables.append({
                    "table_id": f"slide_{slide_idx}_table_{tbl_global_idx}",
                    "page_number": slide_idx + 1,
                    "columns": columns,
                    "rows": rows,
                    "row_count": len(rows),
                    "source": "pptx",
                })
                tbl_global_idx += 1  # type: ignore

    return "\n".join(parts), structured_tables



# ─── Task: Extract Document ────────────────────────────────────────────────
queue = SQLiteTaskQueue()


def handle_document_task(payload: dict):
    # A2 fix: semaphore cap prevents multiple large documents from saturating
    # _WORKER_POOL simultaneously. Blocks caller until a slot is free.
    with _doc_semaphore:
        _do_handle_document_task(payload)


def _do_handle_document_task(payload: dict):
    # Guard against MongoDB being unavailable when worker starts
    if _col() is None:
        logger.error("handle_document_task: MongoDB unavailable, skipping task.")
        return

    doc_id_str = payload["doc_id"]
    doc_id = ObjectId(doc_id_str)
    doc = _col().find_one({"_id": doc_id})  # type: ignore
    if not doc:
        logger.warning("Doc %s not found in DB.", doc_id_str)
        return

    # Bug #1 fix: idempotency guard — skip if already processed or in-flight.
    # Prevents redundant re-extraction after a server restart that replays
    # SQLite 'pending' tasks for documents that were already completed.
    current_status = doc.get("status", "")
    if current_status in ("completed", "extracting", "chunking"):
        logger.info(
            "Doc %s already in status=%s — skipping duplicate task.",
            doc_id_str, current_status,
        )
        return

    _col().update_one(  # type: ignore
        {"_id": doc_id},
        {
            "$set": {"status": "extracting"},
            # Bug #15 fix: always push Python datetime (BSON Date), never .isoformat() strings.
            "$push": {"pipelineLogs": {"stage": "extracting", "timestamp": datetime.now(timezone.utc)}},
        },
    )

    # ── Get file bytes (local first, Azure fallback) ──────────────────
    try:
        file_data = _get_file_bytes(doc)
    except FileNotFoundError as e:
        _col().update_one(  # type: ignore
            {"_id": doc_id},
            {"$set": {"status": "failed", "errorMessage": str(e)}},
        )
        print(f"[ERROR] {e}")
        return

    file_type = doc.get("fileType", "")
    
    # ── Temp Context for safe cleanup (wraps entire task) ─────────────
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_pdf_path = None
        raw_text = ""
        classification_pages = None
        tables = []
        images = []
        
        try:
            if file_type == "application/pdf":
                temp_pdf_path = os.path.join(temp_dir, f"{doc_id_str}.pdf")
                with open(temp_pdf_path, "wb") as f:
                    f.write(file_data)
                extracted_data = extract_pdf_and_tables(file_data, doc_id_str, temp_pdf_path, temp_dir)
                raw_text = extracted_data["raw_text"]
                classification_pages = extracted_data["pages"]
                tables = extracted_data["tables"]
                images = extracted_data["images"]

                # ── Save raw OCR JSON → Azure Blob (Navya's requirement) ─────────
                # Stores the full page-level OCR output (text, confidence, status)
                # alongside the original file so the raw model output is preserved.
                if container_client:
                    try:
                        import json as _json
                        ocr_json_blob_name = f"ocr_json/{doc_id_str}/raw_ocr.json"
                        ocr_payload = _json.dumps({
                            "doc_id": doc_id_str,
                            "pages": extracted_data["pages"],
                            "tables_count": len(extracted_data["tables"]),
                            "images_count": len(extracted_data["images"]),
                        }, default=str)
                        ocr_bc = container_client.get_blob_client(ocr_json_blob_name)
                        ocr_bc.upload_blob(ocr_payload.encode("utf-8"), overwrite=True)
                        # Store the Blob URL in MongoDB for traceability
                        _col().update_one(
                            {"_id": doc_id},
                            {"$set": {"ocrJsonBlobUrl": ocr_bc.url, "ocrJsonBlobName": ocr_json_blob_name}}
                        )
                        print(f"[OK] Raw OCR JSON uploaded to Blob: {ocr_json_blob_name}")
                    except Exception as _e:
                        print(f"[WARN] Raw OCR JSON Blob upload failed (non-fatal): {_e}")

            elif file_type == "text/plain":
                raw_text = file_data.decode("utf-8", errors="replace")
                tables, images = [], []
                classification_pages = None

            elif "document" in file_type:
                raw_text, tables = extract_docx(file_data)
                images = _extract_images_from_docx(file_data, doc_id_str, temp_dir)
                classification_pages = None

            elif "sheet" in file_type:
                raw_text, tables = extract_xlsx(file_data)
                images = [] 
                classification_pages = None

            elif "presentation" in file_type:
                raw_text, tables = extract_pptx(file_data)
                images = _extract_images_from_pptx(file_data, doc_id_str, temp_dir)
                classification_pages = None

            else:
                _col().update_one(  # type: ignore
                    {"_id": doc_id},
                    {"$set": {"status": "failed", "errorMessage": f"Unsupported file type: {file_type}"}},
                )
                return

        except Exception as e:
            logger.error(f"Extraction failed for {doc_id_str}: {e}")
            _col().update_one(  # type: ignore
                {"_id": doc_id},
                {"$set": {"status": "failed", "errorMessage": f"Extraction error: {str(e)}"}},
            )
            return

        # ─── Post-extraction processing (still inside temp_dir context) ───
        normalized = normalize_text(raw_text)
        entities = extract_entities(raw_text)
        # A5 fix removed: variables must be preserved for the final MongoDB upsert.
        sections = build_sections(normalized)

        if classification_pages is None:
            classification_pages = _build_classification_pages(sections)
        # A5 fix removed: variables must be preserved for the final MongoDB upsert.

        _col().update_one(  # type: ignore
            {"_id": doc_id},
            {
                "$set": {"status": "chunking"},
                # Bug #15: datetime object (BSON Date), not isoformat string
                "$push": {"pipelineLogs": {"stage": "chunking", "timestamp": datetime.now(timezone.utc)}},
            },
        )

        section_map: dict = {}
        full_sections_output: list = []
        if classification_pages:
            classify_result = classify_pages({
                "document_id": doc_id_str,
                "pages": [
                    {"page_no": p.get("pageNumber", p.get("page_no", 1)), "text": p.get("text", "")}
                    for p in classification_pages
                ],
            })
            section_map = classify_result.get("sectionMap", {})
            full_sections_output = classify_result.get("sections", [])

        if temp_pdf_path and os.path.exists(temp_pdf_path):
            chunk_objs = text_handler.create_chunks_from_file(doc_id_str, temp_pdf_path)
        else:
            chunk_objs = []
            for sec in sections:
                content = sec.get("content", "").strip()
                if not content: continue
                sec_chunks = text_handler.create_chunks_from_text(
                    doc_id_str, content,
                    section_header=sec.get("sectionTitle", "body"),
                    page_start=1, page_end=1, section_type="body",
                )
                chunk_objs.extend(sec_chunks)
            if not chunk_objs and normalized:
                chunk_objs = text_handler.create_chunks_from_text(
                    doc_id_str, normalized, section_header="body", section_type="body"
                )

        def _embed_chunk(c):
            raw = text_handler.generate_embedding(c.text)
            embed = [float(v) for v in raw] if raw else None
            d = c.model_dump() if hasattr(c, "model_dump") else c.dict()
            d["embedding"] = embed
            d["id"] = c.chunk_id
            d["text_content"] = c.text
            d["rfp_id"] = doc.get("rfpId", "")
            d["vendor_id"] = doc.get("vendorId", "")
            d["section_header"] = c.section
            d["page_range"] = f"{c.page_start}-{c.page_end}"
            return d

        EMBED_WORKERS = min(8, len(chunk_objs) or 1)
        with concurrent.futures.ThreadPoolExecutor(max_workers=EMBED_WORKERS) as executor:
            chunks_with_vectors = list(executor.map(_embed_chunk, chunk_objs))

        text_handler.upsert_chunks(chunks_with_vectors)

        # Bug #7 fix: strip embedding vectors before writing to MongoDB.
        # They are already persisted in ChromaDB; storing them twice wastes
        # space and can push large documents toward the 16MB BSON limit.
        for cv in chunks_with_vectors:
            cv.pop("embedding", None)

        # Confirm no embeddings leaked through
        assert all("embedding" not in cv for cv in chunks_with_vectors), \
            "Embeddings leaked into vectorChunks — this is a bug!"

        # Certificate Validation on Extracted Images
        extracted_certificates = []
        for img in images:
            img_path = img.get("path")
            if img_path and os.path.exists(img_path):
                # Run OCR and heuristics
                try:
                    cert_res = validate_certificate(img_path, is_image=True)
                    if cert_res.get("logo_detected") or cert_res.get("is_trusted") or cert_res.get("cert_type") != "GENERAL" or cert_res.get("is_expired"):
                        cert_res["source_image"] = img.get("blobUrl", "")
                        cert_res["page"] = img.get("page", 1)
                        extracted_certificates.append(cert_res)
                except Exception as e:
                    logger.warning(f"Certificate validation failed on image {img_path}: {e}")

        # Bug #10 fix: strip ephemeral Windows temp paths from image records.
        # The temp directory is deleted when the 'with tempfile.TemporaryDirectory()'
        # context exits. blobUrl is the only durable reference.
        for img in images:
            img.pop("path", None)

        file_metadata = {}
        if temp_pdf_path and os.path.exists(temp_pdf_path):
            file_metadata = get_document_metadata(temp_pdf_path)

        _col().update_one(  # type: ignore
            {"_id": doc_id},
            {
                "$set": {
                    "status": "completed",
                    # Bug #15: datetime object (BSON Date)
                    "processedAt": datetime.now(timezone.utc),
                    "fileMetadata": file_metadata,
                    "rawText": raw_text,
                    "normalizedText": normalized,
                    "normalizedPreview": normalized[:500] if normalized else "",
                    "extractedEntities": entities,
                    "sections": sections,
                    "pageClassifications": classification_pages,
                    "sectionMap": section_map,
                    "collapsedSections": full_sections_output,
                    "extractedTables": tables,
                    "extractedImages": images,
                    "extractedCertificates": extracted_certificates,
                    "vectorChunks": chunks_with_vectors,
                    "embeddingsStatus": {
                        "chunks": len(chunks_with_vectors),
                        "vectorsStored": len(chunks_with_vectors) > 0,
                    },
                },
                # Bug #15: datetime object (BSON Date)
                "$push": {"pipelineLogs": {"stage": "completed", "timestamp": datetime.now(timezone.utc)}},
            },
        )

    print(f"[OK] Document {doc_id_str} processed successfully. "
          f"Chunks={len(chunks_with_vectors)}, Pages={len(classification_pages) if classification_pages else 0}, "
          f"Tables={len(tables)}, Images={len(images)}, Sections={len(section_map)}")



# ─── Task: Compare Documents ─────────────────────────────────────────────
def handle_comparison_task(payload: dict):
    """
    Processes a comparison_jobs entry.
    The payload contains 'job_id' which is str(job['_id']) (MongoDB ObjectId).
    We look up by _id first; if that fails we fall back to jobId UUID field.
    """
    job = None
    job_mongo_id = None

    # Bug #5 fix: guard ObjectId() conversion — an invalid hex string raises
    # bson.errors.InvalidId which would crash the worker task silently.
    # Primary lookup: payload["job_id"] is str(ObjectId) from watch_mongodb_inserts
    try:
        from bson.errors import InvalidId
        job_mongo_id = ObjectId(payload["job_id"])
        job = _db()["comparison_jobs"].find_one({"_id": job_mongo_id})  # type: ignore
    except (InvalidId, Exception):
        job_mongo_id = None
        job = None

    # Fallback: job_id might be the UUID string stored in jobId field
    if not job:
        job = _db()["comparison_jobs"].find_one({"jobId": payload["job_id"]})  # type: ignore
        if job:
            job_mongo_id = job["_id"]

    if not job:
        print(f"[WARN] Comparison job not found in DB: {payload['job_id']}")
        return

    def _fail_job(msg: str):
        _db()["comparison_jobs"].update_one(  # type: ignore
            {"_id": job_mongo_id},
            {"$set": {"status": "failed", "errorMessage": msg, "completedAt": datetime.now(timezone.utc)}},
        )
        print(f"[ERROR] Comparison job {payload['job_id']} failed: {msg}")

    _db()["comparison_jobs"].update_one(  # type: ignore
        {"_id": job_mongo_id},
        {"$set": {"status": "processing", "startedAt": datetime.now(timezone.utc)}},
    )

    # Fetch vendor docs by stored ObjectId strings (most reliable)
    try:
        docA = _col().find_one({"_id": ObjectId(job["docA_id"])})  # type: ignore
        docB = _col().find_one({"_id": ObjectId(job["docB_id"])})  # type: ignore
    except Exception as e:
        print(f"[WARN] Could not look up docs by _id ({e}), falling back to vendorId query")
        docA = _col().find_one(  # type: ignore
            {"vendorId": job.get("vendorA"), "rfpId": job.get("rfpId"), "status": "completed"},
            sort=[("processedAt", -1)],
        )
        docB = _col().find_one(  # type: ignore
            {"vendorId": job.get("vendorB"), "rfpId": job.get("rfpId"), "status": "completed"},
            sort=[("processedAt", -1)],
        )

    if not docA or not docB:
        _fail_job(
            f"Vendor documents not found. "
            f"docA={job.get('docA_id')} found={bool(docA)}, "
            f"docB={job.get('docB_id')} found={bool(docB)}"
        )
        return

    textA = docA.get("normalizedText") or docA.get("rawText", "")
    textB = docB.get("normalizedText") or docB.get("rawText", "")

    if not textA or not textB:
        which = []
        if not textA:
            which.append(f"vendorA='{job.get('vendorA')}' (status={docA.get('status')})'")
        if not textB:
            which.append(f"vendorB='{job.get('vendorB')}' (status={docB.get('status')})'")
        _fail_job(
            f"Documents have no extracted text yet: {', '.join(which)}. "
            "Wait for the worker to finish OCR/extraction and retry."
        )
        return

    # syntactic_scores, compute_semantic_similarity, combine_scores imported at module level

    # Layer 1: Syntactic
    try:
        syn = syntactic_scores(textA, textB)["syntactic_score"]
    except Exception as e:
        print(f"[WARN] Syntactic scoring failed: {e}. Using 0.0")
        syn = 0.0

    # Layer 2: Semantic — use direct text comparison (fast, no chunk iteration needed)
    try:
        sem = compute_semantic_similarity(textA[:4000], textB[:4000])  # cap at 4k chars for speed
    except Exception as e:
        print(f"[WARN] Semantic similarity failed: {e}. Falling back to chunk-based.")
        sem = 0.0
        # Fallback: chunk-based vector search (capped at 50 chunks to prevent hang)
        chunksA = docA.get("vectorChunks", [])[:50]
        if chunksA:
            matches = 0
            for chunk in chunksA:
                try:
                    res = text_handler.search(
                        query=chunk.get("text_content", ""),
                        top_k=1,
                        where={"vendor_id": job["vendorB"], "rfp_id": job["rfpId"]},
                    )
                    if res and res[0].get("distance", 1.0) < 0.25:
                        matches += 1
                except Exception:
                    pass
            total = len(chunksA)
            sem = matches / total if total > 0 else 0.0

    # Layer 3: Combine
    try:
        score_res = combine_scores(syn, sem, {})
        score = score_res["final_score"]
    except Exception as e:
        print(f"[WARN] combine_scores failed: {e}. Using average.")
        score = (syn + sem) / 2.0

    risk = "HIGH" if score < 0.60 else ("MEDIUM" if score < 0.85 else "LOW")

    _db()["comparison_jobs"].update_one(  # type: ignore
        {"_id": job_mongo_id},
        {
            "$set": {
                "layer3": {
                    "completedAt": datetime.now(timezone.utc),
                    "similarityScore": round(float(score), 4),             # type: ignore
                    "riskLevel": risk,
                    "details": {"syntactic": round(float(syn), 4), "semantic": round(float(sem), 4)}, # type: ignore
                }
            }
        },
    )
    logger.info(f"Comparison job {payload['job_id']} completed. Score={score:.3f} Risk={risk}")


# ─── MongoDB Poller ────────────────────────────────────────────────────────
def watch_mongodb_inserts():
    """Enqueue any queued docs/jobs into the SQLite task queue."""
    if _col() is None or _db() is None:
        return
    
    try:
        # 1. Check for queued documents
        queued_docs = list(_col().find({"status": "queued"}))  # type: ignore
        for doc in queued_docs:
            _col().update_one(  # type: ignore
                {"_id": doc["_id"]}, {"$set": {"status": "dispatched"}}
            )
            queue.enqueue(task_name="extract_document", payload={"doc_id": str(doc["_id"])})

        # 2. Check for pending comparison jobs
        pending_jobs = list(_db()["comparison_jobs"].find({"status": "pending"}))  # type: ignore
        for job in pending_jobs:
            _db()["comparison_jobs"].update_one(  # type: ignore
                {"_id": job["_id"]}, {"$set": {"status": "dispatched"}}
            )
            queue.enqueue(task_name="compare_documents", payload={"job_id": str(job["_id"])})
            
    except Exception as e:
        logger.error(f"Error during MongoDB polling: {e}. Will retry in next cycle.", exc_info=True)


# ─── Main Worker Loop ──────────────────────────────────────────────────────
def robust_queue_worker():
    logger.info("Starting BidComply Worker (ultra-fast parallel pipeline)...")
    while True:
        watch_mongodb_inserts()
        task = queue.fetch_next_task()
        if not task:
            time.sleep(2)
            continue

        logger.info("Processing task %s | retry %d/%d", task['task_name'], task['retries'], task['max_retries'])
        try:
            if task["task_name"] == "extract_document":
                handle_document_task(task["payload"])
            elif task["task_name"] == "compare_documents":
                handle_comparison_task(task["payload"])
            # Wrap mark_success so tasks don't get stuck in 'processing' on SQLite errors
            try:
                queue.mark_success(task["task_id"])
            except Exception as _sq_err:
                logger.error("SQLite mark_success failed for task %s: %s", task['task_id'], _sq_err)
            logger.info("Task %s succeeded.", task['task_name'])
        except Exception as e:
            err_msg = traceback.format_exc()
            queue.mark_failed(task["task_id"], task["retries"], task["max_retries"], err_msg)
            logger.error("Task %s failed: %s", task['task_name'], e)
            # Bug #16 fix: exponential backoff before the task becomes eligible for retry.
            # Prevents hammering Azure/MongoDB on repeated transient failures.
            retry_delay = min(2 ** task["retries"], 60)  # 1s, 2s, 4s, … cap at 60s
            if task["retries"] < task["max_retries"]:
                logger.info("Retry backoff: sleeping %ds before next attempt.", retry_delay)
                time.sleep(retry_delay)
            if task["task_name"] == "extract_document":
                if _col() is not None:
                    _col().update_one(
                        {"_id": ObjectId(task["payload"]["doc_id"])},
                        {"$set": {"status": "failed", "errorMessage": str(e)}},
                    )
            elif task["task_name"] == "compare_documents":
                if _db() is not None:
                    _db()["comparison_jobs"].update_one(
                        {"_id": ObjectId(task["payload"]["job_id"])},
                        {"$set": {"status": "failed", "errorMessage": str(e)}},
                    )


def start_worker_thread():
    """Starts the robust_queue_worker in a background daemon thread."""
    worker_thread = threading.Thread(target=robust_queue_worker, daemon=True)
    worker_thread.start()
    logger.info("Background worker thread started.")


if __name__ == "__main__":
    try:
        robust_queue_worker()
    except KeyboardInterrupt:
        logger.info("Worker stopped.")
