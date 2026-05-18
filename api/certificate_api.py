"""
Certificate/RFP comparison API.
Compares two .docx RFP documents using the certificate validation layer.
"""
import re
import logging
import tempfile
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from docx import Document

router = APIRouter()
logger = logging.getLogger(__name__)

try:
    from procedures.certificate_validation.certificate_validator import get_rfp_verdict
    from procedures.certificate_validation.metadata_validator import get_document_metadata, validate_metadata
    from procedures.difference_detection.syntactic_diff import syntactic_scores
    from procedures.difference_detection.semantic_diff import get_embedding, compute_semantic_similarity
    from procedures.difference_detection.hybrid_scorer import compute_hybrid_score
except ImportError as e:
    logger.error("Could not import certificate or diff modules: %s", e)


def _sanitize_filename(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w\-.]", "_", name)
    return name[:200]


def extract_text(p: str) -> str:
    """Extract all paragraph text from a .docx, including tables and headers."""
    try:
        doc = Document(p)
        parts = [para.text for para in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        for section in doc.sections:
            if section.header:
                parts.extend(para.text for para in section.header.paragraphs)
            if section.footer:
                parts.extend(para.text for para in section.footer.paragraphs)
        return "\n".join(filter(None, parts))
    except Exception as e:
        logger.warning("Failed to extract text from %s: %s", p, e)
        return ""


@router.post("/compare")
async def compare_rfps(doc1: UploadFile = File(...), doc2: UploadFile = File(...)):
    """
    Compares two RFP documents.
    Returns metadata mismatches, syntactic score, semantic score, and final verdict.
    """
    if not doc1.filename or not doc1.filename.lower().endswith('.docx'):
        raise HTTPException(status_code=400, detail="doc1 must be a .docx file")
    if not doc2.filename or not doc2.filename.lower().endswith('.docx'):
        raise HTTPException(status_code=400, detail="doc2 must be a .docx file")

    safe_name1 = _sanitize_filename(doc1.filename)
    safe_name2 = _sanitize_filename(doc2.filename)

    with tempfile.TemporaryDirectory() as tmpdir:
        import os
        doc1_path = os.path.join(tmpdir, safe_name1)
        doc2_path = os.path.join(tmpdir, safe_name2)

        with open(doc1_path, "wb") as f1:
            shutil.copyfileobj(doc1.file, f1)
        with open(doc2_path, "wb") as f2:
            shutil.copyfileobj(doc2.file, f2)

        # 1. Metadata Verification
        meta1 = get_document_metadata(doc1_path)
        meta2 = get_document_metadata(doc2_path)
        mismatches = validate_metadata(meta1, meta2)

        # 2. Extract Text
        text1 = extract_text(doc1_path)
        text2 = extract_text(doc2_path)

        if len(text1) < 50 or len(text2) < 50:
            raise HTTPException(status_code=400, detail="One or both documents are empty or unreadable.")

        # 3. Syntactic Match
        syn_result = syntactic_scores(text1, text2)
        syn_score = syn_result.get("combined", 0.0) if isinstance(syn_result, dict) else float(syn_result)

        # 4. Semantic Match
        sem_score = compute_semantic_similarity(text1, text2)

        # 5. Hybrid Verdict (P1.3 fix: use hybrid scorer, not max)
        overall, _, _ = compute_hybrid_score(text1, text2, metadata_issues=mismatches)
        verdict = get_rfp_verdict(overall)

        return {
            "metadata_mismatches": mismatches,
            "syntactic_score": round(syn_score, 4),
            "semantic_score": round(sem_score, 4),
            "hybrid_score": round(overall, 4),
            "rfp_verdict": verdict
        }
