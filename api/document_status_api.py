from typing import Optional
from bson import ObjectId  # type: ignore
from fastapi import APIRouter, HTTPException, Query  # type: ignore
from fastapi.responses import JSONResponse  # type: ignore
from procedures.app_repositories.database import wait_for_db_async  # type: ignore
from procedures.app_utils.helper import bson_safe  # type: ignore
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

@router.get("/documents/{doc_id}/status")
async def document_status(doc_id: str):
    """
    Check the processing status of an uploaded document.
    """
    # A3: non-blocking async wait for MongoDB
    live_db, live_col = await wait_for_db_async(timeout_s=5.0)
    if live_db is None or live_col is None:
        raise HTTPException(status_code=503, detail="Database not ready. Retry in a few seconds.")
    try:
        doc = live_col.find_one(
            {"_id": ObjectId(doc_id)},
            {
                "_id": 1, "status": 1, "fileName": 1, "rfpId": 1, "vendorId": 1,
                "fileType": 1, "fileSize": 1, "uploadedAt": 1,
                "processedAt": 1, "errorMessage": 1, "pipelineLogs": 1,
                "normalizedPreview": 1, "fileMetadata": 1,
                "extractedEntities": 1, "sections": 1,
                "extractedTables": 1, "extractedImages": 1,
                "pageClassifications": 1, "embeddingsStatus": 1
            },
        )
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid document ID format.")

    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    return JSONResponse(content={
        "status": "success",
        "data": bson_safe(doc),
        "message": "Document retrieved successfully."
    })


@router.get("/documents")
async def list_documents(
    rfp_id: Optional[str] = Query(None, description="Filter by RFP ID"),
    vendor_id: Optional[str] = Query(None, description="Filter by Vendor ID"),
    status: Optional[str] = Query(None, description="Filter by processing status"),
    limit: int = Query(20, ge=1, le=100, description="Max documents to return"),
    skip: int = Query(0, ge=0, description="Number of documents to skip"),
):
    """
    List uploaded documents with optional filters.
    Supports filtering by rfp_id, vendor_id, and status.
    """
    # A3: non-blocking async DB wait
    live_db, live_col = await wait_for_db_async(timeout_s=5.0)
    if live_db is None or live_col is None:
        raise HTTPException(status_code=503, detail="Database not ready. Retry in a few seconds.")

    query: dict = {}
    if rfp_id:
        query["rfpId"] = rfp_id
    if vendor_id:
        query["vendorId"] = vendor_id
    if status:
        query["status"] = status

    try:
        cursor = live_col.find(
            query,
            {
                "_id": 1, "status": 1, "fileName": 1, "rfpId": 1, "vendorId": 1,
                "fileType": 1, "fileSize": 1, "uploadedAt": 1, "processedAt": 1,
                "embeddingsStatus": 1, "version": 1,
            },
        ).sort("uploadedAt", -1).skip(skip).limit(limit)
        docs = [bson_safe(d) for d in cursor]
        total = live_col.count_documents(query)
    except Exception as e:
        # B16: generic message — no internal detail exposed to client
        logger.error("list_documents DB query failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Database query failed. Check server logs.")

    return JSONResponse(content={
        "status": "success",
        "data": {
            "documents": docs,
            "total": total,
            "limit": limit,
            "skip": skip,
        },
        "message": f"{len(docs)} document(s) returned."
    })
