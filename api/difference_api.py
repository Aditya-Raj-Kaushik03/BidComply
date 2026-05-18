"""
Difference Detection API.
Compares vendor documents against source documents to identify suspicious overlapping pairs.
"""
import os
import re
import uuid
import logging
import tempfile
import shutil
from typing import List, Annotated
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()
logger = logging.getLogger(__name__)

try:
    from procedures.difference_detection.ingest_and_chunk import auto_read, normalize_text, chunk_text
    from procedures.difference_detection.document_comparator import build_index_from_docs, compare_two_sets
except ImportError as e:
    logger.error("Could not import Difference Detection modules: %s", e)
    auto_read = None  # type: ignore
    build_index_from_docs = None  # type: ignore
    compare_two_sets = None  # type: ignore


def _sanitize_filename(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w\-.]", "_", name)
    return name[:200]


@router.post("/compare")
async def detect_differences(
    vendor_files: Annotated[List[UploadFile], File(description="One or more vendor documents (PDF, DOCX, TXT)")],
    source_files: Annotated[List[UploadFile], File(description="One or more source/RFP documents (PDF, DOCX, TXT)")],
):
    """
    Compares vendor documents against source documents to detect suspicious overlapping pairs.
    Returns a list of significantly matching chunk pairs.
    """
    if not vendor_files or not source_files:
        raise HTTPException(status_code=400, detail="Must provide both vendor_files and source_files")
    if build_index_from_docs is None or compare_two_sets is None:
        raise HTTPException(status_code=503, detail="Difference detection module is unavailable.")

    try:
        with tempfile.TemporaryDirectory() as tmp_source, tempfile.TemporaryDirectory() as tmp_vendor:

            # Save source files
            source_paths = []
            for file in source_files:
                if not file.filename:
                    raise HTTPException(status_code=400, detail="One or more source files is missing a filename.")
                safe = _sanitize_filename(file.filename)
                path = os.path.join(tmp_source, safe)
                with open(path, "wb") as f:
                    shutil.copyfileobj(file.file, f)
                source_paths.append(path)

            # Save vendor files
            vendor_paths = []
            for file in vendor_files:
                if not file.filename:
                    raise HTTPException(status_code=400, detail="One or more vendor files is missing a filename.")
                safe = _sanitize_filename(file.filename)
                path = os.path.join(tmp_vendor, safe)
                with open(path, "wb") as f:
                    shutil.copyfileobj(file.file, f)
                vendor_paths.append(path)

            # Build FAISS index from source docs
            index_b, chunks_b = build_index_from_docs(source_paths)
            if not index_b:
                raise HTTPException(status_code=500, detail="Failed to build FAISS index from source documents.")

            # Chunk vendor files
            chunks_a = []
            for p in vendor_paths:
                text = auto_read(p)
                if not text:
                    continue
                text_n = normalize_text(text)
                for i, ch in enumerate(chunk_text(text_n)):
                    chunks_a.append({
                        "doc_path": p,
                        "chunk_id": f"{os.path.basename(p)}::chunk_{i}",
                        "text": ch
                    })

            if not chunks_a:
                raise HTTPException(status_code=400, detail="Vendor files contained no readable text or chunks.")

            # UUID-based temp CSV to avoid cross-tenant race conditions (P1.4)
            temp_csv = os.path.join(tmp_source, f"suspicious_{uuid.uuid4().hex}.csv")
            results = compare_two_sets(None, chunks_a, index_b, chunks_b, top_k=5, out_csv=temp_csv)

            # Strip internal temp paths from results
            for item in results:
                item["a_doc"] = os.path.basename(item["a_doc"])
                item["b_doc"] = os.path.basename(item["b_doc"])

            return {"suspicious_pairs": results}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Difference detection failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")
