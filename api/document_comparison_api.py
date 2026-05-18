import asyncio
from fastapi import APIRouter, HTTPException  # type: ignore
from fastapi.responses import JSONResponse  # type: ignore
from pydantic import BaseModel, Field  # type: ignore
from procedures.app_repositories.database import wait_for_db_async  # type: ignore

# Import core business logic from our procedures/services
from procedures.difference_detection.syntactic_diff import syntactic_scores  # type: ignore
from procedures.difference_detection.semantic_diff import compute_semantic_similarity  # type: ignore
from procedures.difference_detection.hybrid_scorer import compute_hybrid_score  # type: ignore
from procedures.certificate_validation.metadata_validator import build_metadata_response, validate_metadata  # type: ignore
import logging
from procedures.certificate_validation.certificate_validator import match_certificates  # type: ignore

logger = logging.getLogger(__name__)

router = APIRouter()

class VendorCompareRequest(BaseModel):
    rfp_id: str
    vendor_a: str
    vendor_b: str

class CompareTextRequest(BaseModel):
    # B5 fix: cap text fields to 100 KB — prevents O(n²) SequenceMatcher
    # CPU usage from locking the async event loop for minutes on large inputs.
    text1: str = Field(..., min_length=1, max_length=100_000)
    text2: str = Field(..., min_length=1, max_length=100_000)

class MetadataValidationRequest(BaseModel):
    vendor_meta: dict
    rfp_meta: dict

class CertificateMatchRequest(BaseModel):
    vendor_certs: list
    required_certs: list


@router.post("/compare/vendors")
async def compare_vendors(req: VendorCompareRequest):
    """
    Synchronous in-process comparison between two vendors for a specific RFP.
    """
    # A3: non-blocking async DB wait
    live_db, live_col = await wait_for_db_async(timeout_s=5.0)
    if live_db is None or live_col is None:
        raise HTTPException(status_code=503, detail="Database not ready. Retry in a few seconds.")

    try:
        docA = live_col.find_one(
            {"rfpId": req.rfp_id, "vendorId": req.vendor_a, "status": "completed"},
            sort=[("processedAt", -1)],
        )
        docB = live_col.find_one(
            {"rfpId": req.rfp_id, "vendorId": req.vendor_b, "status": "completed"},
            sort=[("processedAt", -1)],
        )
    except Exception as e:
        logger.error("compare_vendors DB query failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Database query failed. Check server logs.")


    missing = []
    if not docA: missing.append(f"vendor_a='{req.vendor_a}'")
    if not docB: missing.append(f"vendor_b='{req.vendor_b}'")
    
    if missing:
        raise HTTPException(
            status_code=404,
            detail=f"No completed document found for {', '.join(missing)} under rfp_id='{req.rfp_id}'."
        )

    # B11: truncate text to prevent it leaking in exception serialisation
    textA = (docA.get("normalizedText") or docA.get("rawText", ""))[:500_000]
    textB = (docB.get("normalizedText") or docB.get("rawText", ""))[:500_000]

    if not textA or not textB:
        raise HTTPException(status_code=422, detail="Documents missing text payload.")

    # B14 fix: CPU-bound NLP runs in a thread executor with a 60s timeout so
    # it never blocks the async event loop. Large document pairs (500 KB each)
    # can take 10–30s on CPU — without a timeout the route hangs indefinitely.
    def _run_comparison():
        syn_res = syntactic_scores(textA, textB)
        syn = syn_res["syntactic_score"]
        sem = compute_semantic_similarity(textA, textB)
        
        # Integrate metadata validation
        metaA = docA.get("fileMetadata", {})
        metaB = docB.get("fileMetadata", {})
        mismatches = validate_metadata(metaA, metaB) if metaA and metaB else []

        final, _, _ = compute_hybrid_score(textA, textB, metadata_issues=mismatches)
        return syn, sem, final, mismatches

    try:
        loop = asyncio.get_event_loop()
        syn, sem, final, metadata_mismatches = await asyncio.wait_for(
            loop.run_in_executor(None, _run_comparison),
            timeout=60.0,
        )
    except asyncio.TimeoutError:
        logger.error("compare_vendors timed out for rfp=%s vA=%s vB=%s", req.rfp_id, req.vendor_a, req.vendor_b)
        raise HTTPException(status_code=504, detail="Comparison timed out. Documents may be too large.")
    except Exception as e:
        logger.error("compare_vendors computation failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Comparison failed. Check server logs.")

    risk = "HIGH" if final < 0.60 else ("MEDIUM" if final < 0.85 else "LOW")

    return JSONResponse(content={
        "status": "success",
        "data": {
            "rfp_id": req.rfp_id,
            "vendor_a": req.vendor_a,
            "vendor_b": req.vendor_b,
            "similarity_score": round(final, 4),
            "risk_level": risk,
            "details": {
                "syntactic": round(syn, 4),
                "semantic": round(sem, 4),
            },
            "metadata_mismatches": metadata_mismatches,
        },
        "message": "Vendor comparison completed successfully."
    })

# Keeping text level comparisons for granular UI matching
@router.post("/compare/syntactic")
async def compare_syntactic(req: CompareTextRequest):
    scores = syntactic_scores(req.text1, req.text2)
    return {"status": "success", "data": {"layer": 1, "scores": scores}, "message": "Syntactic text comparison completed."}

@router.post("/compare/semantic")
async def compare_semantic(req: CompareTextRequest):
    score = compute_semantic_similarity(req.text1, req.text2)
    return {"status": "success", "data": {"layer": 2, "semantic_similarity": round(score, 4)}, "message": "Semantic text comparison completed."}


@router.post("/compare/hybrid")
async def compare_hybrid(req: CompareTextRequest):
    final_score, syn_score, sem_score = compute_hybrid_score(req.text1, req.text2)
    safe_final = round(float(final_score or 0.0), 4)
    safe_syn   = round(float(syn_score   or 0.0), 4)
    safe_sem   = round(float(sem_score   or 0.0), 4)
    return {
        "status": "success",
        "data": {
            "layer": 3,
            "hybrid_score": safe_final,
            "risk_level": "HIGH" if safe_final < 0.60 else ("MEDIUM" if safe_final < 0.85 else "LOW"),
            "components": {"syntactic": safe_syn, "semantic": safe_sem}
        },
        "message": "Hybrid text comparison completed."
    }

@router.post("/compare/metadata")
async def validate_doc_metadata(req: MetadataValidationRequest):
    result = build_metadata_response(req.vendor_meta, req.rfp_meta)
    return {"status": "success", "data": {"layer": 4, "validation_results": result}, "message": "Metadata validation completed."}

@router.post("/compare/certificates")
async def validate_certs(req: CertificateMatchRequest):
    results = match_certificates(req.vendor_certs, req.required_certs)
    return {"status": "success", "data": {"layer": 4, "certificate_match_results": results}, "message": "Certificate validation completed."}
