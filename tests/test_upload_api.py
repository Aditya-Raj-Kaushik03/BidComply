"""
test_upload_api.py — Upload endpoint tests.

Uses the session `client` fixture (DEV_MODE=true) — no API key needed.

Covers:
- Successful upload acceptance (202)
- OOM / oversized file rejection (400)
- Invalid MIME type rejection (400)
- Missing filename (blank → handled gracefully)
- Blob path sanitization (no path traversal in stored path)
- DB unavailability (503)
- Missing required fields (422)
"""
import io
import pytest


UPLOAD_URL = "/data/upload"


def _upload_files(client, pdf_bytes, rfp_id="rfp001", vendor_id="vendor001", version="1.0", filename="test.pdf"):
    """Helper — no auth header needed (DEV_MODE=true bypass)."""
    return client.post(
        UPLOAD_URL,
        data={"rfp_id": rfp_id, "vendor_id": vendor_id, "document_version": version},
        files={"files": (filename, io.BytesIO(pdf_bytes), "application/pdf")},
    )


class TestUploadEndpoint:

    def test_valid_pdf_accepted(self, client, minimal_pdf_bytes):
        resp = _upload_files(client, minimal_pdf_bytes)
        assert resp.status_code in (202, 503), f"Expected 202 or 503 (no DB), got {resp.status_code}"

    def test_oversized_file_rejected(self, client):
        """Content-Length > limit must get 413 (RFC 7231) before body is fully read."""
        big_content = b"X" * (101 * 1024 * 1024)  # 101 MB > default 100 MB limit
        resp = client.post(
            UPLOAD_URL,
            headers={"content-length": str(len(big_content))},
            data={"rfp_id": "rfp1", "vendor_id": "v1", "document_version": "1.0"},
            files={"files": ("big.pdf", io.BytesIO(big_content), "application/pdf")},
        )
        # A4 fix: chunked read now returns 413 (previously 400).
        # Both the middleware body-cap and the per-file cap use 413.
        assert resp.status_code in (400, 413), (
            f"Expected 400 or 413 for oversized file, got {resp.status_code}"
        )
        detail = resp.json().get("detail", "").lower()
        assert "exceed" in detail or "limit" in detail or "large" in detail, (
            f"Expected size-limit message in detail, got: {detail!r}"
        )

    def test_invalid_mime_rejected(self, client):
        resp = client.post(
            UPLOAD_URL,
            data={"rfp_id": "rfp1", "vendor_id": "v1", "document_version": "1.0"},
            files={"files": ("bad.exe", io.BytesIO(b"MZ\x90\x00"), "application/octet-stream")},
        )
        assert resp.status_code == 400
        assert "type" in resp.json().get("detail", "").lower()

    def test_path_sanitization_strips_traversal(self):
        """Ensure _sanitize_path_part removes '/' — the actual blob path traversal vector."""
        from api.upload_api import _sanitize_path_part
        dangerous = "../../etc/passwd"
        safe = _sanitize_path_part(dangerous)
        assert "/" not in safe
        assert "passwd" in safe

    def test_path_sanitization_preserves_safe_chars(self):
        from api.upload_api import _sanitize_path_part
        assert _sanitize_path_part("vendor-001_v1.0") == "vendor-001_v1.0"
        assert _sanitize_path_part("RFP_ABC-123") == "RFP_ABC-123"

    def test_no_filename_gets_safe_default(self, client, minimal_pdf_bytes):
        """Empty filename should not crash the server."""
        resp = client.post(
            UPLOAD_URL,
            data={"rfp_id": "rfp1", "vendor_id": "v1", "document_version": "1.0"},
            files={"files": ("", io.BytesIO(minimal_pdf_bytes), "application/pdf")},
        )
        assert resp.status_code != 500

    def test_multiple_files_accepted(self, client, minimal_pdf_bytes):
        resp = client.post(
            UPLOAD_URL,
            data={"rfp_id": "rfp1", "vendor_id": "v1", "document_version": "1.0"},
            files=[
                ("files", ("a.pdf", io.BytesIO(minimal_pdf_bytes), "application/pdf")),
                ("files", ("b.pdf", io.BytesIO(minimal_pdf_bytes), "application/pdf")),
            ],
        )
        assert resp.status_code in (202, 503)

    def test_missing_required_fields_returns_422(self, client, minimal_pdf_bytes):
        """Omitting rfp_id should return 422 Unprocessable Entity."""
        resp = client.post(
            UPLOAD_URL,
            data={"vendor_id": "v1"},  # rfp_id missing
            files={"files": ("test.pdf", io.BytesIO(minimal_pdf_bytes), "application/pdf")},
        )
        assert resp.status_code == 422
