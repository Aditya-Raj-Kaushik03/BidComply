from typing import Optional, Any
import re
import unicodedata
import hashlib

# Spacy disabled due to Python 3.14 incompatibility for this demo

def normalize_text(text: str) -> str:
    """
    Performs:
    - Unicode canonical normalization (NFKC)
    - Whitespace cleanup
    - Lowercasing
    - Unit standardization
    """
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"\s+", " ", normalized).strip().lower()

    # Mass / weight
    normalized = re.sub(r"\bkg\b", "kilograms", normalized)
    normalized = re.sub(r"\bg\b", "grams", normalized)

    # Currency
    normalized = re.sub(r"\brs\.?\b", "inr", normalized)
    normalized = re.sub(r"₹", "inr", normalized)

    # Distance
    normalized = re.sub(r"\bkm\b", "kilometers", normalized)

    # Memory / storage sizes
    normalized = re.sub(r"\bmb\b", "megabytes", normalized)
    normalized = re.sub(r"\bgb\b", "gigabytes", normalized)
    normalized = re.sub(r"\btb\b", "terabytes", normalized)

    # Volume
    normalized = re.sub(r"\b(ltr|litre|litres)\b", "liters", normalized)

    return normalized

def mask_value(value: Optional[str]) -> Optional[str]:
    """Mask sensitive numeric values (e.g., 1234567890 -> 12****90)."""
    if not value or len(str(value)) <= 4:
        return None
    v_str = str(value)
    return v_str[0:2] + "****" + v_str[-2:]  # type: ignore

def hash_value(value: Optional[str]) -> Optional[str]:
    """Generate SHA-256 hash for sensitive values."""
    if not value:
        return None
    return hashlib.sha256(str(value).encode()).hexdigest()

def extract_entities(text: str) -> dict[str, Any]:
    """
    Hybrid Extraction Approach:
    - Regex for structured identifiers
    - PII masking + hashing
    """
    company_name = None

    # Bug #11 fix: legal boilerplate section titles that appear at the top of
    # many RFP/proposal documents.  These must never be mistaken for the vendor
    # company name (e.g. "Confidentiality" was previously extracted because it
    # was the first capitalised word in the normalized text).
    _BOILERPLATE_TITLES = re.compile(
        r"^(confidentiality|non.?disclosure|proprietary|disclaimer|"
        r"notice|cover\s+page|table\s+of\s+contents|executive\s+summary|"
        r"introduction|overview|foreword|preamble|addendum|annex(ure)?|"
        r"amendment|corrigendum|clarification)$",
        re.IGNORECASE,
    )

    # 1. Look for explicit labels
    name_match = re.search(
        r"(company name|vendor name|bidder name|name of the company|organization)"
        r"\s*:\s*(.+?)(?=\n|address|email|phone|contact|$)",
        text, re.I,
    )
    if name_match:
        company_name = name_match.group(2).strip()

    # 2. Heuristic: the company name often appears on the first short line that
    #    doesn't look like a generic document header or boilerplate title.
    if not company_name:
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        for first_line in lines[:5]:  # check first 5 lines, not just the first
            if not (5 < len(first_line) < 80):
                continue
            if re.search(r"(response|request|proposal|annexure|bid|tender)", first_line, re.I):
                continue
            if _BOILERPLATE_TITLES.match(first_line):
                continue
            company_name = first_line
            break

    address = None
    address_match = re.search(r"(registered office|office address|address|location)\s*:\s*(.+?)(?=\n|email|phone|contact|$)", text, re.I)
    if address_match:
        address = address_match.group(2).strip()

    if not address:
        # B7 fix: the original pattern used nested quantifiers that cause
        # catastrophic backtracking on long text with no match. Replaced with
        # a linear, non-backtracking pattern anchored to the street keyword.
        _ADDR_RE = re.compile(
            r"(?:road|rd|street|st|nagar|colony|layout|sector|building|plaza)"
            r"[^,\n]{0,80},\s*[A-Za-z][A-Za-z ]{2,20},\s*[A-Za-z][A-Za-z ]{2,20}\s*\d{6}",
            re.IGNORECASE,
        )
        address_fallback = _ADDR_RE.search(text)
        if address_fallback:
            address = address_fallback.group(0).strip()

    email = re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, re.I)
    phone = re.search(r"\b\d{10}\b", text)

    gst = re.search(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]\b", text)
    pan = re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", text)
    cin = re.search(r"\b[L|U]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6}\b", text)

    bank = None
    possible_banks = re.findall(r"\b\d{9,18}\b", text)
    for number in possible_banks:
        if phone and number == phone.group(0):  # type: ignore
            continue
        bank = number
        break

    general_regs = re.findall(r"(registration\s*(?:no|number)?|reg\.?|vendor\s*id|license\s*no|ref\s*no|tender\s*no)[\s:.-]*([A-Z0-9\/-]{6,})", text, re.I)
    
    other_registration_numbers = []
    # Bug #18 fix: filter out None values before deduplication so missing
    # registration numbers don't create a spurious {None} singleton.
    structured_values = set(filter(None, [
        gst.group(0) if gst else None,  # type: ignore
        pan.group(0) if pan else None,  # type: ignore
        cin.group(0) if cin else None,  # type: ignore
    ]))

    for match in general_regs:
        label = match[0].strip().lower()
        value = match[1].strip()

        if not re.search(r"\d", value):
            continue
        if value in structured_values:
            continue

        other_registration_numbers.append({
            "type": label,
            "value": value
        })

    return {
        "companyName": company_name,
        "address": address,
        "email": email.group(0) if email else None,              # type: ignore
        "phoneMasked": mask_value(phone.group(0) if phone else None),  # type: ignore
        "registrationNumbers": {
            "gst": gst.group(0) if gst else None,                # type: ignore
            "pan": pan.group(0) if pan else None,                # type: ignore
            "cin": cin.group(0) if cin else None                 # type: ignore
        },
        "otherRegistrationNumbers": other_registration_numbers,
        "bankAccountMasked": mask_value(bank) if bank else None,
        "bankAccountHash": hash_value(bank) if bank else None
    }

def clean_currency_value(value_str: Any) -> Optional[float]:
    """
    Strips currency symbols, thousand separators and converts to float.
    """
    if not isinstance(value_str, str):
        return None
        
    cleaned = re.sub(r'[^\d\.,\-]', '', str(value_str))
    
    if ',' in cleaned and '.' in cleaned:
        cleaned = cleaned.replace(',', '')
    elif ',' in cleaned and '.' not in cleaned:
        if len(cleaned.split(',')[-1]) <= 2:
            cleaned = cleaned.replace(',', '.')
        else:
            cleaned = cleaned.replace(',', '')

    try:
        return float(cleaned)
    except ValueError:
        return None

def build_sections(text: str) -> list:
    """Split normalized text into structured paragraph sections."""
    paragraphs = re.split(r"\n\s*\n|(?<=\.)\s{2,}", text)
    paragraphs = [p.strip() for p in paragraphs if len(p.strip()) > 20]

    return [
        {"sectionTitle": f"paragraph_{i+1}", "content": p}
        for i, p in enumerate(paragraphs)
    ]

def bson_safe(obj):
    from bson import ObjectId
    from datetime import datetime
    if isinstance(obj, dict):
        return {k: bson_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [bson_safe(v) for v in obj]
    if isinstance(obj, ObjectId):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj
