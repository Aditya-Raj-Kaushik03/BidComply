# layer3_hybrid.py
def combine_scores(syn_score, sem_score, metadata_issues):
    """Combine syntactic and semantic scores with metadata penalties."""
    # Bug #25 fix: guard against None or NaN inputs to prevent TypeError
    try:
        syn_score = float(syn_score or 0.0)
    except (TypeError, ValueError):
        syn_score = 0.0
    try:
        sem_score = float(sem_score or 0.0)
    except (TypeError, ValueError):
        sem_score = 0.0
    import math
    if math.isnan(syn_score): syn_score = 0.0
    if math.isnan(sem_score): sem_score = 0.0

    from procedures.app_config.config import WEIGHT_SYNTACTIC, WEIGHT_SEMANTIC
    assert abs(WEIGHT_SYNTACTIC + WEIGHT_SEMANTIC - 1.0) < 1e-9, \
        "Hybrid score weights must sum to 1.0"
    w_syn, w_sem = WEIGHT_SYNTACTIC, WEIGHT_SEMANTIC

    # Base score calculation
    base = w_syn * syn_score + w_sem * sem_score
    
    # Penalties for metadata mismatches
    penalty = 0.0
    if isinstance(metadata_issues, dict):
        if metadata_issues.get("author_mismatch"): penalty += 0.15
        if metadata_issues.get("logo_mismatch"): penalty += 0.10
        if metadata_issues.get("contact_mismatch"): penalty += 0.05
    elif isinstance(metadata_issues, list):
        for issue in metadata_issues:
            field = str(issue.get("field", "")).lower()
            if "author" in field: penalty += 0.15
            elif "logo" in field: penalty += 0.10
            elif "contact" in field: penalty += 0.05
            elif "title" in field: penalty += 0.05
            else: penalty += 0.02  # General penalty for any other mismatch
            
    final = base - penalty
    final = max(0.0, min(1.0, final))
    
    # Verdict logic
    verdict = "LOW"
    if syn_score > 0.95:
        verdict = "HIGH (exact)"
    elif final >= 0.85:
        verdict = "HIGH"
    elif final >= 0.70:
        verdict = "MEDIUM"
    else:
        verdict = "LOW"
        
    return {
        "base": base,
        "penalty": penalty,
        "final_score": final,
        "verdict": verdict
    }


def compute_hybrid_score(text1: str, text2: str, metadata_issues=None):
    """Backward-compatible wrapper. Returns (final_score, syntactic_score, semantic_score)."""
    if metadata_issues is None:
        metadata_issues = {}
    from procedures.difference_detection.syntactic_diff import syntactic_scores
    from procedures.difference_detection.semantic_diff import compute_semantic_similarity
    syn_res = syntactic_scores(text1, text2)
    syn = syn_res.get("syntactic_score", 0.0)
    sem = compute_semantic_similarity(text1, text2)
    result = combine_scores(syn, sem, metadata_issues)
    return result["final_score"], syn, sem
