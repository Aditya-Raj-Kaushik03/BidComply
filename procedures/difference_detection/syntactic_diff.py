# layer1_syntactic.py
from difflib import SequenceMatcher
from rapidfuzz import fuzz

def normalize_text(t: str) -> str:
    """Normalize text used locally for syntactic comparison."""
    if not t:
        return ""
    t = t.replace('\r', ' ').replace('\n', ' ')
    t = ' '.join(t.split())
    return t.strip().lower()

def syntactic_scores(a: str, b: str):
    """Compute syntactic similarity scores between two text strings."""
    a_n, b_n = normalize_text(a), normalize_text(b)
    
    if not a_n or not b_n:
        return {
            "exact_copy": False,
            "char_sim": 0.0,
            "fuzzy": 0.0,
            "lcs_prop": 0.0,
            "syntactic_score": 0.0
        }

    # exact containment (fast)
    # Check if one is contained in the other, but filter out very short matches
    exact = 1.0 if (a_n in b_n or b_n in a_n) and len(a_n) > 30 and len(b_n) > 30 else 0.0

    # Character-level similarity (0..1)
    seq = SequenceMatcher(None, a_n, b_n)
    char_sim = seq.ratio()

    # Token-based fuzzy (0..100 -> 0..1)
    # token_set_ratio is good for partial matches and reordered tokens
    fuzzy = fuzz.token_set_ratio(a_n, b_n) / 100.0

    # Longest common substring proportion relative to smaller chunk
    match = seq.find_longest_match(0, len(a_n), 0, len(b_n))
    lcs_len = match.size
    denom = max(1, min(len(a_n), len(b_n)))
    lcs_prop = lcs_len / denom

    # Combined syntactic score (interpretable)
    # We take the max because any strong signal indicates potential copying
    syntactic = max(exact, char_sim, fuzzy, lcs_prop)

    return {
        "exact_copy": bool(exact),
        "char_sim": char_sim,
        "fuzzy": fuzzy,
        "lcs_prop": lcs_prop,
        "syntactic_score": syntactic
    }
