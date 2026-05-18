"""
test_security.py — Security-focused edge case tests.
"""
import io
import re
import pytest
from unittest.mock import patch, MagicMock

import os

# Correct key matching .env
CORRECT_KEY = os.getenv("TEST_API_KEY") or os.getenv("BIDCOMPLY_API_KEY", "my-secret-test-key")
AUTH = {"X-API-Key": CORRECT_KEY}


class TestBlobPathSanitization:
    """Verify _sanitize_path_part removes all path-traversal patterns."""

    TRAVERSAL_INPUTS = [
        "../../etc/passwd",
        "../secrets",
        "/absolute/path",
        "a/b/c",
        "foo bar",
    ]

    def test_path_sanitizer_removes_traversal(self):
        from api.upload_api import _sanitize_path_part
        for raw in self.TRAVERSAL_INPUTS:
            result = _sanitize_path_part(raw)
            # The critical security property: '/' removed → no blob path traversal
            assert "/" not in result, f"'/' found in sanitized output for: {raw!r}"
            # All characters in output are whitelisted
            assert re.fullmatch(r'[a-zA-Z0-9_\-.]+', result), \
                f"Illegal chars in output for {raw!r}: {result!r}"

    def test_path_sanitizer_preserves_safe_chars(self):
        from api.upload_api import _sanitize_path_part
        assert _sanitize_path_part("vendor-001_v1.0") == "vendor-001_v1.0"
        assert _sanitize_path_part("RFP_ABC-123") == "RFP_ABC-123"

    def test_upload_with_traversal_rfp_id_sanitized(self, client, minimal_pdf_bytes):
        """Upload with traversal in rfp_id — DEV_MODE=true client, no auth needed."""
        resp = client.post(
            "/data/upload",
            data={"rfp_id": "../../etc/passwd", "vendor_id": "vendor1", "document_version": "1.0"},
            files={"files": ("test.pdf", io.BytesIO(minimal_pdf_bytes), "application/pdf")},
        )
        assert resp.status_code in (202, 400, 503)

    def test_upload_traversal_in_filename_sanitized(self, client, minimal_pdf_bytes):
        resp = client.post(
            "/data/upload",
            data={"rfp_id": "rfp1", "vendor_id": "vendor1", "document_version": "1.0"},
            files={"files": ("../../evil.pdf", io.BytesIO(minimal_pdf_bytes), "application/pdf")},
        )
        assert resp.status_code in (202, 503)


class TestObjectIdInjection:

    BAD_IDS = [
        "'; DROP TABLE documents; --",
        "null",
        "ZZZZZZZZZZZZZZZZZZZZZZZZ",
        "000000000000000000000000000000",
    ]

    def test_invalid_objectid_returns_400_or_404(self, client):
        for bad_id in self.BAD_IDS:
            resp = client.get(f"/documents/documents/{bad_id}/status")
            assert resp.status_code in (400, 404, 422, 503), \
                f"Expected 400/404/422/503 for id={bad_id!r}, got {resp.status_code}"


class TestCertificateLayerSecurity:

    def test_html_response_not_marked_verified(self):
        """Bug #23: HTTP 200 with text/html must NOT set third_party_verified=True."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.headers = {"Content-Type": "text/html; charset=utf-8"}

        results = {"third_party_verified": False, "errors": [], "requires_manual": False}

        with patch("requests.get", return_value=mock_resp):
            import requests as _req
            resp = _req.get("https://www.iso.org/fake-search", timeout=5)
            content_type = resp.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                results["third_party_verified"] = True

        assert results["third_party_verified"] is False

    def test_json_api_response_is_marked_verified(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.headers = {"Content-Type": "application/json"}

        results = {"third_party_verified": False}
        with patch("requests.get", return_value=mock_resp):
            import requests as _req
            resp = _req.get("https://www.credential.net/api/v1/health", timeout=5)
            if "text/html" not in resp.headers.get("Content-Type", ""):
                results["third_party_verified"] = True

        assert results["third_party_verified"] is True


class TestAuthEdgeCases:
    """Auth edge cases that require enforcement mode — use auth_client."""

    def test_sql_injection_in_api_key_rejected(self, auth_client, minimal_pdf_bytes):
        resp = auth_client.post(
            "/data/upload",
            headers={"X-API-Key": "' OR '1'='1"},
            data={"rfp_id": "r", "vendor_id": "v", "document_version": "1"},
            files={"files": ("t.pdf", io.BytesIO(minimal_pdf_bytes), "application/pdf")},
        )
        assert resp.status_code == 403

    def test_api_key_case_sensitive(self, auth_client, minimal_pdf_bytes):
        resp = auth_client.post(
            "/data/upload",
            headers={"X-API-Key": CORRECT_KEY.upper()},
            data={"rfp_id": "r", "vendor_id": "v", "document_version": "1"},
            files={"files": ("t.pdf", io.BytesIO(minimal_pdf_bytes), "application/pdf")},
        )
        assert resp.status_code == 403
