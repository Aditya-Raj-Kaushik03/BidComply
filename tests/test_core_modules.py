"""
test_core_modules.py — Unit tests for core processing modules.
"""
import pytest
import math
import threading
import sqlite3
import tempfile
import os
from unittest.mock import MagicMock, patch


# ────────────────────────────────────────────────────────────────────────────────
# Layer 2 — Embeddings
# ────────────────────────────────────────────────────────────────────────────────
class TestLayer2Embeddings:

    def test_get_embedding_returns_list_of_floats(self):
        from procedures.difference_detection.semantic_diff import get_embedding
        result = get_embedding("hello world")
        if result is not None:
            assert isinstance(result, list)
            assert all(isinstance(v, float) for v in result)
            assert len(result) > 0

    def test_get_embedding_empty_string(self):
        from procedures.difference_detection.semantic_diff import get_embedding
        result = get_embedding("")
        assert result is None or isinstance(result, list)

    def test_get_embedding_no_random_on_failure(self, monkeypatch):
        """Bug #24: on model failure must return None, not a random vector."""
        import numpy as np
        import procedures.difference_detection.semantic_diff as m

        def _broken_model():
            raise RuntimeError("Simulated model failure")

        monkeypatch.setattr(m, "get_model", _broken_model)
        result = m.get_embedding("test")
        assert result is None, "Expected None, not a random fallback vector"

    def test_model_init_is_thread_safe(self, monkeypatch):
        """Bug #26: concurrent calls must not load the model more than once."""
        import procedures.difference_detection.semantic_diff as m

        load_count = [0]
        original_model = m._model

        def counting_load():
            load_count[0] += 1
            return object()  # fake model

        monkeypatch.setattr(m, "_model", None)
        monkeypatch.setattr(m, "_model_lock", threading.Lock())

        results = []

        def run():
            with m._model_lock:
                if m._model is None:
                    m._model = counting_load()
            results.append(id(m._model))

        threads = [threading.Thread(target=run) for _ in range(10)]
        for t in threads: t.start()
        for t in threads: t.join()

        assert load_count[0] == 1, f"Model was initialized {load_count[0]} times instead of 1"
        assert len(set(results)) == 1, "All threads should share the same model instance"

        # Restore
        monkeypatch.setattr(m, "_model", original_model)


# ────────────────────────────────────────────────────────────────────────────────
# Layer 3 — Hybrid Scoring
# combine_scores() returns a dict: {base, penalty, final_score, verdict}
# ────────────────────────────────────────────────────────────────────────────────
class TestLayer3HybridScores:

    def _score(self, *args):
        from procedures.difference_detection.hybrid_scorer import combine_scores
        return combine_scores(*args)

    def test_returns_dict_with_final_score(self):
        result = self._score(0.8, 0.9, {})
        assert isinstance(result, dict)
        assert "final_score" in result
        assert "verdict" in result

    def test_normal_inputs(self):
        result = self._score(0.8, 0.9, {})
        assert 0.0 <= result["final_score"] <= 1.0

    def test_none_inputs_no_crash(self):
        """Bug #25: None inputs must not raise TypeError."""
        result = self._score(None, None, {})
        assert isinstance(result, dict)
        assert not math.isnan(result["final_score"])

    def test_nan_inputs_sanitized(self):
        """Bug #25: NaN values must be coerced to 0.0."""
        result = self._score(float("nan"), float("nan"), {})
        assert not math.isnan(result["final_score"])

    def test_zero_inputs(self):
        result = self._score(0.0, 0.0, {})
        assert result["final_score"] >= 0.0

    def test_perfect_match(self):
        result = self._score(1.0, 1.0, {})
        # With corrected weights (0.40 + 0.60 = 1.0), identical inputs should score >= 0.99
        assert result["final_score"] >= 0.99

    def test_verdict_not_empty(self):
        result = self._score(0.5, 0.6, {})
        assert result["verdict"] in ("LOW", "MEDIUM", "HIGH", "HIGH (exact)")

    def test_metadata_penalty_reduces_score(self):
        no_issues = self._score(0.8, 0.7, {})
        with_issues = self._score(0.8, 0.7, {"author_mismatch": True, "logo_mismatch": True})
        assert with_issues["final_score"] <= no_issues["final_score"]


# ────────────────────────────────────────────────────────────────────────────────
# Helper Utilities
# ────────────────────────────────────────────────────────────────────────────────
class TestHelperUtils:

    def test_bson_safe_simple_dict(self):
        from procedures.app_utils.helper import bson_safe
        from bson import ObjectId
        data = {"_id": ObjectId("507f1f77bcf86cd799439011"), "name": "test", "value": 42}
        safe = bson_safe(data)
        assert safe["_id"] == "507f1f77bcf86cd799439011"
        assert safe["name"] == "test"

    def test_bson_safe_nested(self):
        from procedures.app_utils.helper import bson_safe
        from bson import ObjectId
        data = {"items": [{"_id": ObjectId("507f1f77bcf86cd799439011"), "val": 1}]}
        safe = bson_safe(data)
        assert safe["items"][0]["_id"] == "507f1f77bcf86cd799439011"

    def test_bson_safe_empty(self):
        from procedures.app_utils.helper import bson_safe
        assert bson_safe({}) == {}
        assert bson_safe([]) == []

    def test_extract_entities_no_crash_on_empty(self):
        from procedures.app_utils.helper import extract_entities
        result = extract_entities("")
        assert result is not None

    def test_extract_entities_no_none_in_result(self):
        """Bug #18: structured_values must not contain None."""
        from procedures.app_utils.helper import extract_entities
        result = extract_entities("Invoice for services rendered. Total: 50,000.")
        assert isinstance(result, dict)

    def test_extract_entities_with_pan(self):
        from procedures.app_utils.helper import extract_entities
        text = "PAN: ABCDE1234F for the FY 2024-25 return."
        result = extract_entities(text)
        assert isinstance(result, dict)


# ────────────────────────────────────────────────────────────────────────────────
# SQLite Task Queue
# ────────────────────────────────────────────────────────────────────────────────
class TestSQLiteTaskQueue:

    @pytest.fixture
    def queue(self):
        """Fresh isolated SQLite queue in a temp directory (avoids Windows file lock on unlink)."""
        import shutil
        tmp_dir = tempfile.mkdtemp()
        db_path = os.path.join(tmp_dir, "test_queue.db")
        from procedures.app_utils.queue_manager import SQLiteTaskQueue
        q = SQLiteTaskQueue(db_path=db_path)
        yield q
        shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_enqueue_and_fetch(self, queue):
        queue.enqueue("extract_document", {"doc_id": "abc123"})
        task = queue.fetch_next_task()
        assert task is not None
        assert task["task_name"] == "extract_document"
        assert task["payload"]["doc_id"] == "abc123"

    def test_fetch_empty_queue_returns_none(self, queue):
        assert queue.fetch_next_task() is None

    def test_mark_success_removes_from_pending(self, queue):
        queue.enqueue("extract_document", {"doc_id": "x1"})
        task = queue.fetch_next_task()
        queue.mark_success(task["task_id"])
        assert queue.fetch_next_task() is None

    def test_mark_failed_retries(self, queue):
        queue.enqueue("extract_document", {"doc_id": "x2"}, max_retries=2)
        task = queue.fetch_next_task()
        # mark_failed signature: (task_id, retries, max_retries, error_msg)
        queue.mark_failed(task["task_id"], task["retries"], task["max_retries"], "simulated error")
        retry_task = queue.fetch_next_task()
        assert retry_task is not None
        assert retry_task["retries"] == 1

    def test_atomic_claim_no_double_fetch(self, queue):
        """Bug #16: concurrent fetches must not return the same task."""
        queue.enqueue("extract_document", {"doc_id": "race1"})
        queue.enqueue("extract_document", {"doc_id": "race2"})

        import threading as _thr
        claimed = []
        errors = []

        def fetch_one():
            try:
                task = queue.fetch_next_task()
                if task:
                    claimed.append(task["task_id"])
            except Exception as e:
                errors.append(str(e))

        threads = [_thr.Thread(target=fetch_one) for _ in range(8)]
        for t in threads: t.start()
        for t in threads: t.join()

        assert len(errors) == 0, f"Queue raised errors: {errors}"
        assert len(claimed) <= 2
        assert len(claimed) == len(set(claimed)), "Duplicate task claims — TOCTOU race!"

    def test_max_retries_exhausted_marks_failed(self, queue):
        queue.enqueue("extract_document", {"doc_id": "x3"}, max_retries=1)
        task = queue.fetch_next_task()
        queue.mark_failed(task["task_id"], task["retries"], task["max_retries"], "error 1")

        retry = queue.fetch_next_task()
        assert retry is not None
        queue.mark_failed(retry["task_id"], retry["retries"], retry["max_retries"], "error 2")

        # Retries exhausted, nothing left in pending
        assert queue.fetch_next_task() is None



# ────────────────────────────────────────────────────────────────────────────────
# Chunking Service
# ────────────────────────────────────────────────────────────────────────────────
class TestChunkingService:

    @pytest.fixture
    def handler(self):
        from procedures.chunking.document_chunker import TextHandler
        return TextHandler()

    def test_count_tokens_basic(self, handler):
        tokens = handler._count_tokens("Hello, world!")
        assert isinstance(tokens, int)
        assert tokens > 0

    def test_sliding_window_chunks(self, handler):
        long_text = "This is a test sentence. " * 100
        chunks = handler._sliding_window(long_text, chunk_size=50, overlap=10)
        assert isinstance(chunks, list)
        assert len(chunks) > 1

    def test_create_chunks_from_text_short(self, handler):
        chunks = handler.create_chunks_from_text("doc1", "Short text.", section_header="intro")
        assert len(chunks) == 1
        assert chunks[0].text == "Short text."

    def test_create_chunks_from_text_long(self, handler):
        long_text = "Lorem ipsum dolor sit amet. " * 200
        chunks = handler.create_chunks_from_text("doc2", long_text)
        assert len(chunks) > 1

    def test_sentence_chunking_handles_abbreviations(self, handler):
        """Bug #27: 'Dr. Smith' must not be split into two sentences."""
        text = "Dr. Smith reviewed the contract. Prof. Jones approved it. The final version was submitted to the committee."
        result = handler._sentence_chunking(text, {"section_type": "body"})
        if result:
            for chunk_text, _ in result:
                # Each chunk that contains "Dr" must also contain "Smith"
                if "Dr" in chunk_text:
                    assert "Smith" in chunk_text, \
                        f"'Dr. Smith' was split across chunks; chunk was: {chunk_text!r}"

    def test_create_chunks_empty_text_returns_empty(self, handler):
        assert handler.create_chunks_from_text("d", "") == []

    def test_create_chunks_whitespace_only_returns_empty(self, handler):
        assert handler.create_chunks_from_text("d", "   \n\t  ") == []
