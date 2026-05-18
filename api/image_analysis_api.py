"""
Image / Logo Analysis API.
Detects known logos in certificate images using ORB template matching.
"""
import re
import logging
import os
import tempfile
import shutil
from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter()
logger = logging.getLogger(__name__)

# Templates directory, relative to the certificate_validation package
_TEMPLATES_DIR = os.path.join(
    os.path.dirname(__file__), "..", "procedures", "certificate_validation", "templates"
)

try:
    from procedures.certificate_validation.logo_detector import detect_logo
except ImportError as e:
    logger.error("Could not import logo_detector: %s", e)
    detect_logo = None  # type: ignore


def _sanitize_filename(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w\-.]", "_", name)
    return name[:200]


@router.post("/detect")
async def detect_certificate_logo(image: UploadFile = File(...)):
    """
    Detects known logos in a certificate image based on templates in
    procedures/certificate_validation/templates.
    """
    if not image.filename or not image.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Only .png, .jpg, and .jpeg files are supported")

    if detect_logo is None:
        raise HTTPException(status_code=503, detail="Logo detection module is unavailable.")

    safe_name = _sanitize_filename(image.filename)

    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, safe_name)
        with open(img_path, "wb") as f:
            shutil.copyfileobj(image.file, f)

        try:
            results = detect_logo(img_path, template_dir=_TEMPLATES_DIR)
            return results
        except Exception as e:
            logger.error("Logo detection failed: %s", e, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/calibrate")
async def calibrate_certificate_logo(image: UploadFile = File(...)):
    """
    Runs ORB calibration on a known-good certificate image to retrieve threshold
    recommendations. Results are written to server logs.
    """
    if not image.filename or not image.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Only .png, .jpg, and .jpeg files are supported")

    safe_name = _sanitize_filename(image.filename)

    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, safe_name)
        with open(img_path, "wb") as f:
            shutil.copyfileobj(image.file, f)

        try:
            from procedures.certificate_validation.logo_detector import calibrate  # type: ignore
            calibrate(img_path)
            return {"message": "Calibration complete. Check server logs for threshold recommendations."}
        except Exception as e:
            logger.error("Calibration failed: %s", e, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error")
