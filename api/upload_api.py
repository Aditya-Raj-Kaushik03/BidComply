"""
Upload API — Non-blocking Async Upload
=======================================
Flow:
  1. Read file bytes into memory (fast, local)
  2. Insert MongoDB record immediately → status: "uploading"
  3. Return 202 Accepted + doc_id INSTANTLY to the caller
  4. BackgroundTask: Upload bytes to Azure Blob, then update
     MongoDB to status "queued" and enqueue to worker.

This means the caller gets a response in milliseconds regardless
of file size or Azure network latency.
"""
import asyncio
import re
from datetime import datetime, timezone
from typing import List, Annotated
from fastapi import APIRouter, BackgroundTasks, UploadFile, File, Form, HTTPException, Request  # type: ignore
from fastapi.responses import JSONResponse  # type: ignore
from bson import ObjectId  # type: ignore
from procedures.app_repositories.database import wait_for_db_async  # type: ignore
from procedures.app_storage.blob_manager import container_client  # type: ignore
from procedures.app_utils.queue_manager import SQLiteTaskQueue  # type: ignore
from procedures.app_pipelines.worker import extract_docx, extract_xlsx, extract_pptx  # type: ignore
from procedures.app_utils.helper import normalize_text, extract_entities, build_sections  # type: ignore
import fitz  # type: ignore


def _sanitize_path_part(part: str) -> str:
    """Remove any characters that could allow path traversal or injection."""
    return re.sub(r'[^a-zA-Z0-9_\-.]', '_', part)

def _extract_pdf_text_sync(buffer: bytes) -> str:
    """Helper to synchronously extract text from PDF bytes for the preprocess endpoint."""
    doc = fitz.open(stream=buffer, filetype="pdf")
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text().strip())
    doc.close()
    return "\n\n".join(text_parts).strip()

router = APIRouter()

ALLOWED_TYPES = {
    "application/pdf",
    "text/plain",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
from procedures.app_config.config import MAX_FILE_SIZE_BYTES, MAX_IMAGE_SIZE_BYTES
import logging
logger = logging.getLogger(__name__)

_queue = SQLiteTaskQueue()

# B22: version string must look like 1.0 / 2.1.3 / 10.0.0.1
_VERSION_RE = re.compile(r"^\d{1,4}(\.\d{1,4}){0,3}$")


MAGIC_BYTES: dict = {
    "application/pdf": b"%PDF",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": b"PK\x03\x04",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": b"PK\x03\x04",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": b"PK\x03\x04",
    "text/plain": None,  # No magic bytes required
}


def _check_magic_bytes(content: bytes, content_type: str, filename: str) -> None:
    """Raise HTTPException 400 if content doesn't match declared content type."""
    magic = MAGIC_BYTES.get(content_type)
    if magic and not content.startswith(magic):
        raise HTTPException(
            status_code=400,
            detail=f"File content does not match declared type '{content_type}' for '{filename}'. "
                   "Possible content-type spoofing.",
        )


async def _background_upload_and_queue(
    doc_id: str,
    blob_path: str,
    content: bytes,
    file_name: str,
):
    """
    Runs AFTER the API has already responded 202.
    1. Streams bytes to Azure Blob.
    2. Updates MongoDB with blobName + blobUrl + status='queued'.
    3. Enqueues the extraction task to the worker.
    """
    oid = ObjectId(doc_id)
    # A3: non-blocking — waits for MongoDB without parking the event loop.
    _, live_col = await wait_for_db_async(timeout_s=5.0)

    # ── 1. Azure Blob upload (the slow part, now off the hot path) ────────
    blob_url = None
    try:
        if container_client:
            blob_client = container_client.get_blob_client(blob_path)
            await asyncio.to_thread(
                blob_client.upload_blob, content, overwrite=True, connection_timeout=60
            )
            blob_url = blob_client.url
            logger.info("Azure upload complete for doc_id=%s blob=%s", doc_id, blob_path)
        else:
            # Azure not configured — mark failed immediately
            if live_col is not None:
                live_col.update_one(
                    {"_id": oid},
                    {"$set": {
                        "status": "failed",
                        "errorMessage": "Azure Blob not configured. Set AZURE_CONNECTION_STRING in .env.",
                    }},
                )
            return
    except Exception as e:
        logger.error("Azure upload failed for doc_id=%s: %s", doc_id, e, exc_info=True)
        if live_col is not None:
            live_col.update_one(
                {"_id": oid},
                {"$set": {"status": "failed", "errorMessage": "Azure upload error — check server logs."}},
            )
        return

    # ── 2. Update MongoDB — now we have a real blobName ──────────────────
    # NOTE: We set status to "dispatched" (not "queued") so that
    # watch_mongodb_inserts() does NOT pick this up and enqueue it a
    # second time — the _queue.enqueue() call below is the only dispatch.
    if live_col is not None:
        live_col.update_one(
            {"_id": oid},
            {
                "$set": {
                    "blobName": blob_path,
                    "blobUrl": blob_url,
                    "status": "dispatched",
                },
                "$push": {
                    "pipelineLogs": {
                        # Bug #15 fix: use datetime object (BSON Date), not .isoformat() string.
                        # This ensures all pipelineLog timestamps sort correctly in MongoDB.
                        "stage": "queued",
                        "timestamp": datetime.now(timezone.utc),
                    }
                },
            },
        )

    # ── 3. Enqueue to worker (exactly once) ───────────────────────────────
    _queue.enqueue("extract_document", {"doc_id": doc_id})
    logger.info("Doc %s dispatched for extraction.", doc_id)


@router.post("/upload", status_code=202)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    files: Annotated[List[UploadFile], File(description="One or more files to upload (PDF, DOCX, XLSX, PPTX, TXT)")],
    rfp_id: str = Form(..., description="Unique ID of the Request for Proposal"),
    vendor_id: str = Form(..., description="Unique ID or name of the bidding vendor"),
    document_version: str = Form("1.0", description="Version string for this document"),
):
    """
    Upload documents for ML processing.

    Returns 202 Accepted immediately with doc_id(s).
    Azure upload and worker queuing happen in the background.
    Poll GET /api/documents/{doc_id} to track status:
      uploading → queued → extracting → chunking → completed
    """
    # A3: use async wrapper — avoids parking the uvicorn event loop thread.
    live_db, live_col = await wait_for_db_async(timeout_s=5.0)
    if live_col is None:
        raise HTTPException(status_code=503, detail="Database not ready. Retry in a few seconds.")

    # B22: validate document_version is a semver-style string
    if not _VERSION_RE.match(document_version):
        raise HTTPException(
            status_code=400,
            detail=f"'document_version' must be a version string like '1.0' or '2.1.3'. Got: {document_version!r}",
        )

    # Bug #4 fix: Pre-check Content-Length header before reading body into memory
    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Request body exceeds the {MAX_FILE_SIZE_BYTES // (1024*1024)} MB size limit.",
        )

    uploaded = []

    for file in files:
        # Resolve filename — UploadFile.filename is typed str | None
        filename: str = file.filename or "unknown"

        # B3: caps rfp_id / vendor_id / document_version to prevent oversized
        # MongoDB documents and blob paths from a crafted request.
        if len(rfp_id) > 128 or len(vendor_id) > 128:
            raise HTTPException(
                status_code=400,
                detail="rfp_id and vendor_id must each be ≤ 128 characters.",
            )

        # ── Validate file type ─────────────────────────────────────────────
        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid file type '{file.content_type}' for '{filename}'. "
                    f"Allowed: PDF, DOCX, XLSX, PPTX, TXT."
                ),
            )

        # ── A4: Chunked read — caps peak RAM to MAX_FILE_SIZE_BYTES + 64 KiB ─
        # Instead of await file.read() which loads the full file into heap,
        # we accumulate in 64 KiB chunks and reject as soon as we exceed the
        # limit. This bounds memory usage regardless of the declared Content-Length.
        _MAX_CHUNK = 65536
        content = bytearray()
        while True:
            chunk = await file.read(_MAX_CHUNK)
            if not chunk:
                break
            content += chunk
            if len(content) > MAX_FILE_SIZE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"'{filename}' exceeds the {MAX_FILE_SIZE_BYTES // (1024*1024)} MB size limit.",
                )
        content = bytes(content)

        # H3 fix: Magic-bytes validation — reject content-type spoofing
        _check_magic_bytes(content, file.content_type, filename)

        # Bug #5 fix: Sanitize all path components to prevent path traversal/injection
        safe_rfp_id      = _sanitize_path_part(rfp_id)
        safe_vendor_id   = _sanitize_path_part(vendor_id)
        safe_version     = _sanitize_path_part(document_version)
        safe_filename    = _sanitize_path_part(filename)
        blob_path = f"{safe_rfp_id}/{safe_vendor_id}/{safe_version}/{safe_filename}"

        # ── Insert MongoDB record IMMEDIATELY ─────────────────────────────
        # status = "uploading" while the background task streams to Azure.
        result = live_col.insert_one({
            "rfpId": rfp_id,
            "vendorId": vendor_id,
            "version": document_version,
            "fileName": filename,
            "blobName": None,       # filled in by background task
            "blobUrl": None,        # filled in by background task
            "fileType": file.content_type,
            "fileSize": len(content),
            "uploadedAt": datetime.now(timezone.utc),
            "status": "uploading",
            "pipelineLogs": [
                # Bug #15: use datetime object (BSON Date), not .isoformat() string
                {"stage": "uploading", "timestamp": datetime.now(timezone.utc)}
            ],
        })

        doc_id = str(result.inserted_id)

        # ── Schedule Azure upload + queue → runs AFTER we return ──────────
        background_tasks.add_task(
            _background_upload_and_queue,
            doc_id,
            blob_path,
            content,
            filename,
        )

        uploaded.append({
            "fileName": filename,
            "docId": doc_id,
            "status": "uploading",
            "message": "File accepted. Azure upload in progress. Poll /api/documents/{docId} for status.",
        })

    return JSONResponse(
        status_code=202,
        content={
            "status": "success",
            "data": {"files": uploaded},
            "message": f"{len(uploaded)} file(s) accepted and queued for processing."
        },
    )

# ======================================================
# ============== DATA PREPROCESSING API =================
# ======================================================

@router.post("/preprocess")
async def preprocess_documents(files: Annotated[List[UploadFile], File(description="One or more files to preprocess (PDF, DOCX, XLSX, PPTX, TXT)")]):
    """
    Data Preprocessing API

    Accepts one or multiple document files and performs:
    - Text extraction
    - Text normalization
    - Named Entity Extraction
    - Paragraph sectioning

    NOTE:
    This endpoint ONLY performs preprocessing.
    Returns structured JSON output for each file.
    """

    processed_files = []

    for file in files:
        if file.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {file.filename}"
            )

        content = await file.read()

        # H4 fix: file size guard on preprocess endpoint
        if len(content) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"'{file.filename}' exceeds the {MAX_FILE_SIZE_BYTES // (1024*1024)} MB size limit.",
            )

        if file.content_type == "application/pdf":
            raw_text = _extract_pdf_text_sync(content)
        elif file.content_type == "text/plain":
            raw_text = content.decode("utf-8", errors="replace")
        elif "wordprocessingml.document" in file.content_type:
            raw_text, _ = extract_docx(content)
        elif "spreadsheetml.sheet" in file.content_type:
            raw_text, _ = extract_xlsx(content)
        elif "presentationml.presentation" in file.content_type:
            raw_text, _ = extract_pptx(content)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {file.filename}"
            )

        normalized = normalize_text(raw_text)
        entities = extract_entities(raw_text)
        sections = build_sections(normalized)

        processed_files.append({
            "fileName": file.filename,
            "rawTextPreview": str(raw_text)[:500] if raw_text else "",  # type: ignore
            "normalizedTextPreview": str(normalized)[:500] if normalized else "",  # type: ignore
            "entities": entities,
            "sections": sections
        })

    return {
        "message": "Preprocessing completed successfully",
        "processedFiles": processed_files
    }

