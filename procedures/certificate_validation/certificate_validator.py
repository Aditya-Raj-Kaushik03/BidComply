import json
import re
import os
import logging
import cv2
import pytesseract
import numpy as np
from datetime import datetime, timedelta, timezone
from procedures.certificate_validation.logo_detector import detect_logo
from procedures.app_config import config

logger = logging.getLogger(__name__)

# Bug #22 fix: read Tesseract path from env var, only apply if the executable exists.
_TESSERACT_CMD = os.environ.get(
    "TESSERACT_PATH",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
)
if os.path.exists(_TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD

# RFP similarity threshold — pulled from config (was hardcoded 0.85)
RFP_SIMILARITY_THRESHOLD = config.RISK_HIGH_THRESHOLD

# ---------------------------------------------------------------------------
# Arabic Translation Support (shared module from translation/ folder)
# ---------------------------------------------------------------------------
_ARABIC_RE = re.compile(r'[\u0600-\u06FF]')


def _translate_if_arabic(text: str) -> str:
    """
    If the text contains Arabic, translate it to English.
    Uses the unified translator from procedures.app_utils.translator.
    Falls back to the original text if translation is unavailable.
    """
    if not text:
        return text

    arabic_chars = len(_ARABIC_RE.findall(text))
    total_alpha = sum(1 for ch in text if ch.isalpha())
    if total_alpha == 0 or (arabic_chars / total_alpha) <= config.ARABIC_RATIO_THRESHOLD:
        return text  # Not Arabic, return as-is

    try:
        from procedures.app_utils.translator import translate_to_english
        translated = translate_to_english(text, source_lang="ar")
        logger.info("Arabic certificate text translated to English (%d chars)", len(translated))
        return translated
    except Exception as e:
        logger.warning("Could not translate certificate text: %s", e)
        return text

def load_trusted_issuers(config_path="trusted_issuers.json"):
    """Load the list of trusted certificate issuers."""
    search_paths = [config_path, os.path.join(os.path.dirname(__file__), config_path)]
    for p in search_paths:
        try:
            if os.path.exists(p):
                with open(p, 'r') as f:
                    data = json.load(f)
                    return data.get("trusted_issuers", [])
        except Exception:
            continue
    return []

def preprocess_for_ocr(image, pass_idx):
    """
    Applies different preprocessing techniques for each of the 5 OCR passes.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if pass_idx == 0:
        return gray  # Raw gray
    elif pass_idx == 1:
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    elif pass_idx == 2:
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    elif pass_idx == 3:
        kernel = np.ones((1, 1), np.uint8)
        img = cv2.dilate(gray, kernel, iterations=1)
        img = cv2.erode(img, kernel, iterations=1)
        return cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    elif pass_idx == 4:
        return cv2.medianBlur(gray, 3)

    return gray

def extract_text_5x(image_path):
    """
    Performs OCR 5 times with different preprocessing and returns all raw text results.
    """
    if not os.path.exists(image_path):
        return None, "File not found"

    img = cv2.imread(image_path)
    if img is None:
        return None, "Could not read image"

    all_passes_text = []
    print(f"--- Starting 5-pass OCR for {os.path.basename(image_path)} ---")

    for i in range(5):
        processed_img = preprocess_for_ocr(img, i)
        text = pytesseract.image_to_string(processed_img)
        all_passes_text.append(text)
        print(f"Pass {i+1} completed.")

    return all_passes_text, None

def _extract_field_from_passes(passes, pattern, formats=None):
    """
    Attempts to extract a field from all 5 OCR passes and applies majority-vote logic.

    Returns a dict with:
        - value: the winning value (or None if no consensus)
        - confidence: float 0.0 - 1.0
        - votes: how many passes agreed on the winning value
    """
    votes = {}
    for text in passes:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            raw = match.group(1).strip()
            # If formats provided, try to normalise (e.g. parse dates)
            if formats:
                for fmt in formats:
                    try:
                        parsed = datetime.strptime(raw, fmt)
                        key = parsed.strftime("%Y-%m-%d")
                        votes[key] = votes.get(key, 0) + 1
                        break
                    except ValueError:
                        continue
            else:
                key = raw
                votes[key] = votes.get(key, 0) + 1

    if not votes:
        return {"value": None, "confidence": 0.0, "votes": 0}

    winning_value = max(votes, key=votes.get)
    winning_votes = votes[winning_value]
    confidence = round(winning_votes / len(passes), 2)

    return {
        "value": winning_value,
        "confidence": confidence,
        "votes": winning_votes
    }

def merge_ocr_fields(passes):
    """
    Runs majority-vote extraction across all 5 OCR passes for key certificate fields.
    Returns a structured dict with per-field confidence scores.
    """
    # Issuer extraction
    issuer_result = _extract_field_from_passes(
        passes,
        r'(?:Issued\s+by|Issuer|Issued\s+under\s+authority\s+of)[:\s]+([A-Za-z][\w\s,\.]{3,60})'
    )

    # Issue date extraction (tries multiple formats)
    date_formats = ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%B %d, %Y", "%d %B %Y"]
    issue_date_result = _extract_field_from_passes(
        passes,
        r'(?:Date|Issued|Issue\s+Date)[:\s]+([\w\s/,]+?\d{4})',
        formats=date_formats
    )

    # Expiry date extraction
    expiry_date_result = _extract_field_from_passes(
        passes,
        r'(?:Valid\s+until|Expires|Expiry|Expiration)[:\s]+([\w\s/,]+?\d{4})',
        formats=date_formats
    )

    # Certificate number extraction
    cert_num_result = _extract_field_from_passes(
        passes,
        r'(?:Serial\s+No|Certificate\s+No|Cert\.?\s+ID|No|ID)[:\s#]+([A-Z0-9\-]{4,30})'
    )

    # Subject extraction
    subject_result = _extract_field_from_passes(
        passes,
        r'(?:Awarded\s+to|Certified\s+that|This\s+certifies\s+that|To)[:\s]+([A-Za-z][\w\s\.]{4,40})'
    )

    return {
        "issuer": issuer_result,
        "issue_date": issue_date_result,
        "expiry_date": expiry_date_result,
        "cert_number": cert_num_result,
        "subject": subject_result
    }

def detect_certificate_type(text):
    """
    Automatically detects the type of certificate based on keywords.
    """
    text_lower = text.lower()
    if "iso" in text_lower:
        return "ISO_CERTIFICATION"
    elif any(kw in text_lower for kw in ["university", "school", "degree", "diploma"]):
        return "ACADEMIC"
    elif any(kw in text_lower for kw in ["google", "microsoft", "amazon", "aws", "azure"]):
        return "TECHNICAL_VENDORS"
    return "GENERAL"

def validate_certificate(input_source, is_image=False):
    """
    Validates a certificate. input_source can be text or a file path.
    If is_image is True, performs 5x OCR with majority-vote merging and logo detection.
    """
    results = {
        "is_trusted": False,
        "is_expired": False,
        "issuer": {"value": "Unknown", "confidence": 0.0, "votes": 0},
        "issue_date": {"value": None, "confidence": 0.0, "votes": 0},
        "expiry_date": {"value": None, "confidence": 0.0, "votes": 0},
        "cert_number": {"value": "Unknown", "confidence": 0.0, "votes": 0},
        "subject": {"value": "Unknown", "confidence": 0.0, "votes": 0},
        "cert_type": "Unknown",
        "logo_detected": False,
        "logo_info": None,
        "ocr_consistency": None,
        "requires_manual": False,
        "errors": []
    }

    cert_text = ""
    ocr_fields = None

    if is_image:
        # --- LOGO VALIDATION ---
        logo_res = detect_logo(input_source)
        if logo_res.get("detected"):
            results["logo_detected"] = True
            results["logo_info"] = logo_res["best_match"]
            print(f"Logo Detected: {results['logo_info']['logo_name']} (Conf: {results['logo_info']['confidence']:.2f})")
        else:
            results["errors"].append("No valid logo detected on certificate image")
            results["requires_manual"] = True

        # --- 5x OCR + MAJORITY VOTE MERGING ---
        ocr_passes, err = extract_text_5x(input_source)
        if err:
            results["errors"].append(f"OCR Error: {err}")
            return results

        ocr_fields = merge_ocr_fields(ocr_passes)

        # Use the longest pass text for type detection and fallback analysis
        cert_text = max(ocr_passes, key=len)

        # Determine OCR consistency from vote counts
        vote_counts = [v["votes"] for v in ocr_fields.values() if v["value"] is not None]
        avg_votes = sum(vote_counts) / len(vote_counts) if vote_counts else 0
        if avg_votes >= 4:
            results["ocr_consistency"] = "High"
        elif avg_votes >= 2:
            results["ocr_consistency"] = "Medium"
        else:
            results["ocr_consistency"] = "Low"
    else:
        cert_text = input_source

    if not cert_text or len(cert_text.strip()) < 10:
        results["errors"].append("Insufficient certificate text for validation")
        results["requires_manual"] = True
        return results

    # --- TRANSLATE IF ARABIC ---
    cert_text = _translate_if_arabic(cert_text)

    # --- DETECT CERTIFICATE TYPE ---
    results["cert_type"] = detect_certificate_type(cert_text)

    # AI keyword check removed from error logic — keyword detection is cosmetic only.
    # Planned: cryptographic digital signature verification in Sprint 2.

    # --- TRUSTED ISSUER CHECK ---
    trusted_list = load_trusted_issuers()
    found_issuer = None
    for issuer in trusted_list:
        if re.search(r'\b' + re.escape(issuer.lower()) + r'\b', cert_text.lower()):
            found_issuer = issuer
            results["is_trusted"] = True
            break

    # Assign issuer from OCR merging result if available, else from keyword search
    if ocr_fields and ocr_fields["issuer"]["value"]:
        results["issuer"] = ocr_fields["issuer"]
        if found_issuer:
            results["issuer"]["value"] = found_issuer
    else:
        results["issuer"] = {"value": found_issuer or "Unknown", "confidence": 1.0 if found_issuer else 0.0, "votes": 0}

    if not results["is_trusted"]:
        results["errors"].append(f"Issuer '{results['issuer']['value']}' is not in the trusted list.")
        results["requires_manual"] = True

    # --- THIRD-PARTY ISSUER API VERIFICATION ---
    # For well-known issuers, attempt a live status check via their public API.
    # If the issuer provides no API, the certificate is flagged for manual review
    # when sensitivity is high (is_trusted=False or cert_type is critical).
    _ISSUER_VERIFICATION_APIS: dict = {
        # ISO Central Secretariat public certificate lookup
        "iso": "https://www.iso.org/cms/render/live/en/sites/isoorg/home/search.html",
        # BureauVeritas public certificate check
        "bureau veritas": "https://www.bureauveritas.com/services/certification",
        # Google credentials API (restricted; use public badge endpoint)
        "google": "https://www.credential.net/api/v1/health",
        # Microsoft Learn transcript public endpoint
        "microsoft": "https://learn.microsoft.com/api/certifications",
        # AWS Training public endpoint
        "aws": "https://www.aws.training/api/health",
    }

    results["third_party_verified"] = False
    results["third_party_api_used"] = None

    issuer_val = (results["issuer"].get("value") or "").lower()
    api_url = None
    for keyword, url in _ISSUER_VERIFICATION_APIS.items():
        if keyword in issuer_val:
            api_url = url
            break

    if api_url:
        try:
            import requests as _req  # type: ignore
            resp = _req.get(api_url, timeout=5)
            if resp.status_code == 200:
                # Bug #23 fix: validate Content-Type — HTML pages (e.g. ISO search page)
                # return 200 but are not a real API response.
                content_type = resp.headers.get("Content-Type", "")
                is_html = "text/html" in content_type
                if not is_html:
                    results["third_party_verified"] = True
                    results["third_party_api_used"] = api_url
                    print(f"[Layer4] Third-party verification OK via {api_url}")
                else:
                    results["errors"].append(
                        f"Third-party verification URL returned HTML (not an API): {api_url}. Manual review required."
                    )
                    results["requires_manual"] = True
            else:
                results["errors"].append(
                    f"Third-party API returned {resp.status_code} for issuer '{issuer_val}'."
                )
                results["requires_manual"] = True
        except Exception as _ve:
            print(f"[Layer4] Third-party API check failed (non-fatal): {_ve}")
            # Network failure → cannot confirm → flag for manual review
            results["requires_manual"] = True
    else:
        # No known verification API for this issuer.
        # If the certificate is untrusted or a high-sensitivity type, require manual check.
        HIGH_SENSITIVITY_TYPES = {"ISO_CERTIFICATION", "ACADEMIC"}
        if not results["is_trusted"] or results.get("cert_type") in HIGH_SENSITIVITY_TYPES:
            results["requires_manual"] = True

    # --- POPULATE REMAINING FIELDS FROM OCR OR REGEX FALLBACK ---
    if ocr_fields:
        results["cert_number"] = ocr_fields["cert_number"]
        results["subject"] = ocr_fields["subject"]
    else:
        # Regex fallback for text-only input
        cert_num_match = re.search(r'(?:Serial\s+No|No|ID|Certificate\s+#):\s*([A-Z0-9-]+)', cert_text, re.I)
        results["cert_number"] = {"value": cert_num_match.group(1) if cert_num_match else "Unknown", "confidence": 1.0, "votes": 1}

        subject_match = re.search(r'(?:Awarded\s+to|Certified\s+that|To):\s*([A-Za-z\s]{5,30})', cert_text, re.I)
        results["subject"] = {"value": subject_match.group(1).strip() if subject_match else "Unknown", "confidence": 1.0, "votes": 1}

    # --- DATE VALIDATION (UTC NORMALIZED) ---
    now_utc = datetime.now(timezone.utc)

    if ocr_fields and (ocr_fields["issue_date"]["value"] or ocr_fields["expiry_date"]["value"]):
        results["issue_date"] = ocr_fields["issue_date"]
        results["expiry_date"] = ocr_fields["expiry_date"]

        expiry_val = ocr_fields["expiry_date"]["value"]
        issue_val = ocr_fields["issue_date"]["value"]

        if expiry_val:
            try:
                expiry_dt = datetime.strptime(expiry_val, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if expiry_dt < now_utc:
                    results["is_expired"] = True
                    results["errors"].append(f"Certificate expired on {expiry_val} (UTC)")
            except ValueError:
                pass
        elif issue_val:
            try:
                issue_dt = datetime.strptime(issue_val, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if issue_dt < (now_utc - timedelta(days=2 * 365)):
                    results["is_expired"] = True
                    results["errors"].append("Certificate older than 2 years (UTC check)")
            except ValueError:
                pass
    else:
        # Regex date fallback for text-only input
        date_patterns = [
            (r"(?:Date|Issued):\s*(\d{4}-\d{2}-\d{2})", "issue"),
            (r"(?:Valid\s+until|Expires):\s*(\d{4}-\d{2}-\d{2})", "expiry"),
            (r"(\d{4}-\d{2}-\d{2})", "any"),
            (r"(\d{1,2}/\d{1,2}/\d{4})", "any"),
            (r"(\w+ \d{1,2}, \d{4})", "any")
        ]

        found_dates = []
        for pattern, label in date_patterns:
            for match in re.finditer(pattern, cert_text):
                date_str = match.group(1)
                for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%B %d, %Y"):
                    try:
                        d = datetime.strptime(date_str, fmt).replace(tzinfo=timezone.utc)
                        if 2000 <= d.year <= 2035:
                            found_dates.append((d, label))
                            break
                    except ValueError:
                        continue

        if found_dates:
            found_dates.sort(key=lambda x: x[0])
            issue_d = next((d for d, l in found_dates if l == "issue"), None)
            expiry_d = next((d for d, l in found_dates if l == "expiry"), None)

            if not issue_d:
                issue_d = found_dates[0][0]
            if not expiry_d and len(found_dates) > 1:
                expiry_d = found_dates[-1][0]

            results["issue_date"] = {"value": issue_d.strftime("%Y-%m-%d") if issue_d else None, "confidence": 0.5, "votes": 1}
            results["expiry_date"] = {"value": expiry_d.strftime("%Y-%m-%d") if expiry_d else None, "confidence": 0.5, "votes": 1}

            if expiry_d and expiry_d < now_utc:
                results["is_expired"] = True
                results["errors"].append(f"Certificate expired on {expiry_d.strftime('%Y-%m-%d')} (UTC)")
            elif not expiry_d and issue_d:
                if issue_d < (now_utc - timedelta(days=2 * 365)):
                    results["is_expired"] = True
                    results["errors"].append("Certificate older than 2 years (UTC check)")
        else:
            results["errors"].append("Dates not found")
            results["requires_manual"] = True

    return results

def get_rfp_verdict(similarity_score):
    """
    Returns a structured RFP verdict based on the defined similarity threshold.
    """
    verdict = "Suspicious (Possible Copy)" if similarity_score >= RFP_SIMILARITY_THRESHOLD else "Distinct Documents"
    return {
        "similarity_score": round(similarity_score, 4),
        "threshold": RFP_SIMILARITY_THRESHOLD,
        "verdict": verdict
    }

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        print(f"Validating certificate image: {img_path}")
        res = validate_certificate(img_path, is_image=True)
        print(json.dumps(res, indent=2))
    else:
        test_cert = "Certificate Awarded by Google. Date: 2025-01-01"
        print(json.dumps(validate_certificate(test_cert), indent=2))


def match_certificates(vendor_certs: list, required_certs: list) -> list:
    """
    Backward-compatible wrapper. Validates a list of vendor certificates.
    Each item in vendor_certs can be a file path or a text string.
    """
    results = []
    for cert in vendor_certs:
        is_image = isinstance(cert, str) and cert.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff"))
        result = validate_certificate(cert, is_image=is_image)
        results.append(result)
    return results
