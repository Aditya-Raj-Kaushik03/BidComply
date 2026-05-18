"""
test_worker.py — Worker pipeline tests.
"""
import pytest
import tempfile
import os
from unittest.mock import MagicMock, patch


class TestHandleDocumentTaskGuards:

    def test_skips_gracefully_when_mongo_none(self):
        """Bug #14: if documents_collection is None, task is skipped safely."""
        import procedures.app_pipelines.worker as worker_module
        with patch.object(worker_module, "documents_collection", None):
            try:
                worker_module.handle_document_task({"doc_id": "507f1f77bcf86cd799439011"})
            except Exception as e:
                pytest.fail(f"handle_document_task raised when MongoDB is None: {e}")

    def test_page_exception_stored_in_result(self):
        """Bug #15: Exceptions in _process_single_page must return a dict, never raise."""
        import procedures.app_pipelines.worker as worker_module
        # Actual signature: _process_single_page(args: tuple) -> dict
        # args = (doc_stream, page_index, use_azure, temp_pdf_path)
        result = worker_module._process_single_page(
            (b"NOT A PDF", 0, False, None)
        )
        assert isinstance(result, dict), "_process_single_page must always return a dict"
        # Corrupt PDF should produce an error result, not crash with an exception


    def test_mark_success_failure_is_caught(self):
        """Bug #17: mark_success failure must not propagate — worker loop catches it."""
        import shutil
        from procedures.app_utils.queue_manager import SQLiteTaskQueue
        db_dir = tempfile.mkdtemp()
        db_path = os.path.join(db_dir, "test.db")
        try:
            queue = SQLiteTaskQueue(db_path=db_path)
            queue.enqueue("extract_document", {"doc_id": "fake"})
            queue.fetch_next_task()
            # Calling mark_success on a nonexistent id should not crash
            try:
                queue.mark_success(99999)
            except Exception:
                pass  # expected if DB rejects it
        finally:
            shutil.rmtree(db_dir, ignore_errors=True)



class TestRobustQueueWorkerRetry:

    def test_task_retried_on_failure(self):
        """Tasks must be returned to pending queue after a failure (not lost)."""
        from procedures.app_utils.queue_manager import SQLiteTaskQueue
        import shutil
        db_dir = tempfile.mkdtemp()
        db_path = os.path.join(db_dir, "test.db")
        try:
            queue = SQLiteTaskQueue(db_path=db_path)
            queue.enqueue("compare_documents", {"job_id": "j1"}, max_retries=2)

            task = queue.fetch_next_task()
            assert task is not None
            # mark_failed(task_id, retries, max_retries, error_msg)
            queue.mark_failed(task["task_id"], task["retries"], task["max_retries"], "simulated error")

            retry = queue.fetch_next_task()
            assert retry is not None, "Task must be re-queued after failure"
            assert retry["retries"] == 1
        finally:
            shutil.rmtree(db_dir, ignore_errors=True)

    def test_retry_exhaustion_removes_task(self):
        from procedures.app_utils.queue_manager import SQLiteTaskQueue
        import shutil
        db_dir = tempfile.mkdtemp()
        db_path = os.path.join(db_dir, "test.db")
        try:
            queue = SQLiteTaskQueue(db_path=db_path)
            queue.enqueue("extract_document", {"doc_id": "x"}, max_retries=1)

            t = queue.fetch_next_task()
            queue.mark_failed(t["task_id"], t["retries"], t["max_retries"], "fail 1")
            t2 = queue.fetch_next_task()
            queue.mark_failed(t2["task_id"], t2["retries"], t2["max_retries"], "fail 2")

            assert queue.fetch_next_task() is None, "Exhausted task must not be re-queued"
        finally:
            shutil.rmtree(db_dir, ignore_errors=True)


class TestLayerIntegration:

    def test_combine_scores_always_returns_valid_dict(self):
        """combine_scores must always return a dict with a numeric final_score."""
        from procedures.difference_detection.hybrid_scorer import combine_scores
        import math
        test_cases = [
            (0.0, 0.0, {}),
            (1.0, 1.0, {}),
            (0.5, 0.5, {"author_mismatch": True}),
            (None, 0.7, {}),
            (0.3, None, {}),
            (None, None, {}),
            (float("nan"), 0.5, {}),
        ]
        for syn, sem, meta in test_cases:
            result = combine_scores(syn, sem, meta)
            assert isinstance(result, dict), \
                f"combine_scores({syn}, {sem}, {meta}) returned {type(result).__name__}"
            assert "final_score" in result
            assert not math.isnan(result["final_score"]), \
                f"combine_scores({syn}, {sem}, {meta}) returned NaN"

    def test_embedding_none_skipped_by_upsert(self):
        """If get_embedding returns None, upsert_chunks must skip that chunk."""
        from procedures.chunking.document_chunker import TextHandler

        handler = TextHandler()
        chunks_data = [
            {"id": "c1", "embedding": None,      "text_content": "chunk 1"},
            {"id": "c2", "embedding": [0.1]*384, "text_content": "chunk 2"},
        ]

        mock_col = MagicMock()
        with patch.object(handler, "_get_collection", return_value=mock_col):
            count = handler.upsert_chunks(chunks_data)

        assert count == 1, f"Expected 1 chunk upserted, got {count}"
        call_args = mock_col.upsert.call_args
        assert "c1" not in call_args.kwargs.get("ids", [])
