"""
Page-Level Semantic Classification  (Jacob's Sprint-1 Task)
============================================================
Two-stage pipeline:
  1) HuggingFace zero-shot classification (typeform/distilbert-base-uncased-mnli)
     – GPU-accelerated when available, CPU fallback
  2) Enhanced heuristic fallback with:
     - Currency symbol boosters (₹ $ € → commercial)
     - ISO / certificate keyword boosters (→ certificate)
     - Numbered-clause patterns  (→ legal)
     - Negative-weight penalties for cross-label confusion

Section collapsing:   adjacent pages with the same label are collapsed into
                      contiguous sections and exported as a sectionMap.

Output is fully compliant with the Sprint-1 schema.
"""

import re
import logging

logger = logging.getLogger(__name__)

# ── Lazy HuggingFace loader ────────────────────────────────────────────────
_zero_shot_classifier = None


def _get_classifier():
    """Load the zero-shot pipeline once, cache globally."""
    global _zero_shot_classifier
    if _zero_shot_classifier is not None:
        return _zero_shot_classifier

    try:
        import torch
        from transformers import pipeline
        from procedures.app_config.config import HF_TOKEN, CLASSIFIER_MODEL
        device = 0 if torch.cuda.is_available() else -1
        logger.info(f"Loading HuggingFace zero-shot classifier ({CLASSIFIER_MODEL}, device={device})…")
        _zero_shot_classifier = pipeline(
            "zero-shot-classification",
            model=CLASSIFIER_MODEL,
            device=device,
            token=HF_TOKEN,
        )
        logger.info("HuggingFace classifier loaded successfully.")
    except Exception as e:
        logger.error(f"Could not load HuggingFace classifier: {e}. Heuristic-only mode active.")
        _zero_shot_classifier = False  # don't retry

    return _zero_shot_classifier


# ── Label space ────────────────────────────────────────────────────────────
CANDIDATE_LABELS = ["commercial", "certificate", "technical", "annexure", "legal"]

# ── Heuristic keyword tables ────────────────────────────────────────────────
KEYWORDS = {
    "commercial": [
        "pricing schedule", "financial bid", "bill of materials", "bom",
        "commercial terms", "financial proposal", "price breakdown", "taxes",
        "rate card", "invoice", "quotation", "price schedule", "unit price",
        "total cost", "payment terms", "lumpsum", "break-up", "tax invoice",
        "currency", "usd", "inr", "estimate", "grand total", "discount",
        "amount payable", "cost breakdown",
    ],
    "certificate": [
        "iso certified", "certification", "valid until", "compliance certificate",
        "audit report", "quality standard", "registration certificate", "licence",
        "validity", "accreditation", "authorized", "permit", "certificate of",
        "certified by", "issued by", "expiry date", "issuance date",
    ],
    "technical": [
        "technical scope", "functional requirement", "service level agreement",
        "system architecture", "specifications", "solution design", "technical bid",
        "framework", "cpu", "gpu", "ram", "storage", "display", "spec value",
        "os & security", "warranty", "scalability", "latency", "throughput",
        "uptime", "availability", "interface", "api", "protocol", "hardware",
        "software", "infrastructure", "configuration", "deployment", "methodology",
        "approach", "implementation",
    ],
    "annexure": [
        "appendix", "annexure", "reference", "attachment", "exhibit",
        "supplement", "addendum", "index", "list of tables", "list of figures",
    ],
    "legal": [
        "disclaimer", "liability", "jurisdiction", "indemnity", "force majeure",
        "arbitration", "confidentiality", "intellectual property",
        "non-disclosure", "nda", "terms and conditions", "t&c", "agreement",
        "contract", "clause", "notice", "termination", "governing law",
        "warranties and representations",
    ],
}

# Currency symbols → commercial boost
_CURRENCY_RE = re.compile(r"[₹$€£¥]|(?<!\w)(usd|inr|eur|gbp|jpy|aed)(?!\w)", re.I)

# ISO / certification → certificate boost
_ISO_RE = re.compile(
    r"\biso\s*\d{4,5}\b"
    r"|\bcertif(?:ied|ication|icate)\b"
    r"|\baccredit(?:ed|ation)\b",
    re.I,
)

# Numbered clauses (e.g., "1.", "2.1", "Section 3.") → legal boost
_CLAUSE_RE = re.compile(r"^\s*(?:section\s*)?\d+(?:\.\d+)*\.?\s", re.MULTILINE | re.I)

# Negative-weight penalties (prevent cross-label false positives)
NEGATIVE_WEIGHTS = {
    "commercial": ["disclaimer", "shall bear all its costs", "not liable", "appendix", "annexure"],
    "certificate": ["pricing", "total cost", "liability", "technical scope"],
    "technical":   ["disclaimer", "indemnity", "pricing breakdown", "grand total"],
}


# ── Heuristic classifier ───────────────────────────────────────────────────
def _heuristic_score(text_lower: str) -> dict[str, float]:
    """Return a normalised score dict [0..1] for each label."""
    scores: dict[str, float] = {label: 0.0 for label in KEYWORDS}

    # Keyword hits
    for label, kws in KEYWORDS.items():
        for kw in kws:
            scores[label] += text_lower.count(kw)

    # Negative penalties
    for label, neg_kws in NEGATIVE_WEIGHTS.items():
        for kw in neg_kws:
            if kw in text_lower:
                scores[label] -= 4.0 * text_lower.count(kw)

    # ── Jacob's Sprint-1 heuristic boosters ──────────────────────────
    # Currency symbols → strong commercial signal
    currency_hits = len(_CURRENCY_RE.findall(text_lower))
    scores["commercial"] += currency_hits * 2.0

    # ISO / certificate patterns → certificate signal
    iso_hits = len(_ISO_RE.findall(text_lower))
    scores["certificate"] += iso_hits * 3.0

    # Numbered clauses → legal signal
    clause_hits = len(_CLAUSE_RE.findall(text_lower))
    scores["legal"] += clause_hits * 0.5

    # Clip negatives to zero; normalise to [0, 1]
    for label in scores:
        if scores[label] < 0:
            scores[label] = 0.0

    total = sum(scores.values()) or 1.0
    return {label: round(v / total, 4) for label, v in scores.items()}


def classify_page_heuristic(text_lower: str) -> tuple[str, float]:
    """Heuristic-only classification — fallback when NLP is unavailable."""
    scores = _heuristic_score(text_lower)
    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]

    if best_score == 0.0:
        return "technical", 0.30   # safe default

    # Confidence: higher if the winner is clearly ahead of second place
    sorted_vals = sorted(scores.values(), reverse=True)
    gap = sorted_vals[0] - (sorted_vals[1] if len(sorted_vals) > 1 else 0.0)
    confidence = min(0.90, 0.50 + gap * 2.0)
    return best_label, round(confidence, 4)


# ── Primary classifier (NLP + heuristic fusion) ───────────────────────────
def classify_page_text(text: str) -> tuple[str, float]:
    """
    Classify a single page's text.
    Returns (label, confidence_score).

    Strategy (Ultra-Fast):
      1. Run heuristic scoring (instant).
      2. If heuristic confidence > 0.55, return it immediately.
      3. Otherwise, try zero-shot classification (slower) as fallback, unless the score was 0.
    """
    if not text or not text.strip():
        return "annexure", 0.0

    text_clean = text.strip()
    text_truncated = " ".join(text_clean.split()[:400])
    text_lower = text_truncated.lower()

    # ── Stage 1: Ultra-fast heuristic classfier ──────────────────────────────
    h_scores = _heuristic_score(text_lower)
    h_label  = max(h_scores, key=h_scores.get)
    h_score  = h_scores[h_label]
    
    # Heuristic is fast — if it has ANY reasonable signal, return immediately.
    # Threshold = 0.35 (was 0.55) so the slow HuggingFace model is almost never invoked.
    if h_score >= 0.35:
        return h_label, round(h_score, 4)

    # ── Stage 2: HuggingFace zero-shot (only if heuristic is uncertain) ──────
    classifier = _get_classifier()
    nlp_label, nlp_score = None, 0.0

    if classifier:
        try:
            result = classifier(text_truncated, CANDIDATE_LABELS, multi_label=False)
            nlp_label = result["labels"][0]
            nlp_score = result["scores"][0]
            
            # Use NLP if it is confident
            if nlp_score >= 0.50:
                logger.debug(f"NLP fallback classified '{nlp_label}' with confidence {nlp_score:.3f}")
                return nlp_label, round(nlp_score, 4)
        except Exception as e:
            logger.error(f"NLP classification error: {e}")

    # ── Stage 3: Pure heuristic fallback ──────────────────────────────────────
    if h_score == 0.0:
        return "technical", 0.30  # Default when all fail
    return h_label, round(min(0.80, 0.45 + h_score * 0.5), 4)


# ── Section collapsing ─────────────────────────────────────────────────────
def _collapse_to_sections(page_labels: list[dict]) -> list[dict]:
    """
    Collapse adjacent pages sharing the same label into contiguous sections.
    Returns a list of section dicts following the Sprint-1 schema.
    """
    valid = sorted(
        [p for p in page_labels if "error_code" not in p],
        key=lambda x: x["page_no"],
    )
    if not valid:
        return []

    sections: list[dict] = []
    curr_label = valid[0]["label"]
    start_p    = valid[0]["page_no"]
    end_p      = valid[0]["page_no"]

    for p in valid[1:]:
        if p["label"] == curr_label and p["page_no"] == end_p + 1:
            end_p = p["page_no"]
        else:
            sections.append({
                "sectionType": curr_label,
                "pageRange":   f"{start_p}-{end_p}",
                "pageCount":   end_p - start_p + 1,
                "contentRefs": [],
            })
            curr_label = p["label"]
            start_p    = p["page_no"]
            end_p      = p["page_no"]

    sections.append({
        "sectionType": curr_label,
        "pageRange":   f"{start_p}-{end_p}",
        "pageCount":   end_p - start_p + 1,
        "contentRefs": [],
    })
    return sections


def _build_section_map(page_labels: list[dict]) -> dict[str, list[int]]:
    """
    Build a compact  label → [page_numbers]  map for MongoDB storage.
    Example: {"commercial": [3,4,5], "technical": [1,2], "certificate": [6]}
    """
    section_map: dict[str, list[int]] = {}
    for p in page_labels:
        if "error_code" in p:
            continue
        section_map.setdefault(p["label"], []).append(p["page_no"])
    return section_map


# ── Public API ─────────────────────────────────────────────────────────────
def classify_pages(input_payload: dict) -> dict:
    """
    Module 2: Page-Level Semantic Classification  (Sprint-1 schema compliant).

    Input:
    {
      "document_id": "<string>",
      "pages": [ { "page_no": <int>, "text": "<string>" } ]
    }

    Output:
    {
      "document_id": "<string>",
      "page_labels": [ { "page_no": <int>, "label": "<str>", "confidence": <float> } ],
      "sections":    [ { "sectionType": "<str>", "pageRange": "<str>", "pageCount": <int> } ],
      "sectionMap":  { "<label>": [<page_nos>] }        ← for MongoDB storage
    }
    """
    document_id = input_payload.get("document_id", "unknown")
    pages        = input_payload.get("pages", [])

    if not isinstance(pages, list):
        return {
            "document_id": document_id,
            "page_labels": [],
            "sections":    [],
            "sectionMap":  {},
            "error_code":  "INVALID_INPUT",
            "message":     "Pages must be a list.",
        }

    page_labels: list[dict] = []

    for page in pages:
        page_no = page.get("page_no")
        if page_no is None:
            continue
        text = page.get("text", "")
        try:
            label, confidence = classify_page_text(text)
            page_labels.append({"page_no": page_no, "label": label, "confidence": confidence})
        except Exception as e:
            logger.error(f"Error classifying page {page_no}: {e}")
            page_labels.append({
                "page_no":    page_no,
                "label":      "unclassified",
                "confidence": 0.0,
                "error_code": "CLASSIFICATION_FAILED",
                "message":    str(e),
            })

    sections    = _collapse_to_sections(page_labels)
    section_map = _build_section_map(page_labels)

    return {
        "document_id": document_id,
        "page_labels": page_labels,
        "sections":    sections,
        "sectionMap":  section_map,
    }
