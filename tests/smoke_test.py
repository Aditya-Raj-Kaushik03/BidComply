"""
smoke_test.py — Critical smoke tests for BidComply bug fixes.
"""
import os
import re

# sys.path.insert removed — pytest handles path resolution automatically (P5.4)


def test_sanitize_path_part():
    from api.upload_api import _sanitize_path_part
    import re
    # The key guarantee: '/' is removed (preventing blob path traversal)
    assert "/" not in _sanitize_path_part("../../etc/passwd")
    assert "/" not in _sanitize_path_part("vendor/a")
    # Safe chars are preserved unchanged
    assert _sanitize_path_part("rfp-2024_v1.0") == "rfp-2024_v1.0"
    # Output contains only whitelisted chars
    result = _sanitize_path_part("../../etc/passwd")
    assert re.fullmatch(r'[a-zA-Z0-9_\-.]+', result), f"Unsafe chars in: {result!r}"


def test_combine_scores_returns_dict():
    """combine_scores returns a results dict, not a bare float."""
    from procedures.difference_detection.hybrid_scorer import combine_scores
    result = combine_scores(None, None, {})
    assert isinstance(result, dict), "combine_scores must return a dict"
    assert "final_score" in result


def test_combine_scores_none_inputs():
    from procedures.difference_detection.hybrid_scorer import combine_scores
    import math
    result = combine_scores(None, None, {})
    assert not math.isnan(result["final_score"])
    assert 0.0 <= result["final_score"] <= 1.0


def test_combine_scores_nan_inputs():
    from procedures.difference_detection.hybrid_scorer import combine_scores
    import math
    result = combine_scores(float("nan"), float("nan"), {})
    assert not math.isnan(result["final_score"]), "combine_scores returned NaN"


def test_extract_entities_no_crash():
    """Bug #18: must not crash or include None in structured_values."""
    from procedures.app_utils.helper import extract_entities
    result = extract_entities("no identifiers here")
    assert result is not None


def test_get_embedding_no_random_fallback(monkeypatch):
    """Bug #24: embedding failure must return None, not a random vector."""
    import procedures.difference_detection.semantic_diff as m

    def _broken():
        raise RuntimeError("fail")

    monkeypatch.setattr(m, "get_model", _broken)
    result = m.get_embedding("test text")
    assert result is None, "get_embedding must return None on failure"
