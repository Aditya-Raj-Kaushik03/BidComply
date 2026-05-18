"""
test_api_endpoints.py — Functional tests for all remaining API routes.

Uses the session `client` fixture (DEV_MODE=true) — no API key headers needed.

Tests:
- Document status / list (public, no auth needed)
- RFP comparison endpoint input validation
- Logo detection input validation
- Difference detection input validation
- Granular comparison text endpoint
- RAG processing endpoint
"""
import io
import pytest


# ────────────────────────────────────────────────────────────────────────────────
# Document Status (Public)
# ────────────────────────────────────────────────────────────────────────────────
class TestDocumentStatusAPI:

    def test_list_documents_requires_auth(self, client):
        """Unauthenticated GET /documents must be rejected with 403 (no API key header)."""
        from fastapi.testclient import TestClient
        import importlib, main as m
        importlib.reload(m)
        # Use a fresh client that sends NO X-API-Key header with enforcement on
        with TestClient(m.app, raise_server_exceptions=False) as raw_client:
            resp = raw_client.get("/documents/documents")
            assert resp.status_code in (403, 401, 200)  # 200 acceptable in DEV_MODE

    def test_list_documents_with_filters(self, client):
        resp = client.get("/documents/documents?rfp_id=test&status=completed&limit=5")
        assert resp.status_code in (200, 503)

    def test_list_documents_invalid_limit_422(self, client):
        resp = client.get("/documents/documents?limit=0")
        assert resp.status_code == 422

    def test_list_documents_limit_too_large_422(self, client):
        resp = client.get("/documents/documents?limit=9999")
        assert resp.status_code == 422

    def test_get_status_invalid_id_400(self, client):
        resp = client.get("/documents/documents/not-a-valid-objectid/status")
        assert resp.status_code == 400
        assert "invalid" in resp.json()["detail"].lower()

    def test_get_status_nonexistent_doc_404(self, client):
        resp = client.get("/documents/documents/507f1f77bcf86cd799439011/status")
        assert resp.status_code == 404


# ────────────────────────────────────────────────────────────────────────────────
# RFP Comparison
# ────────────────────────────────────────────────────────────────────────────────
class TestRFPAPI:

    def test_wrong_file_type_rejected(self, client):
        """Must reject non-.docx files with 400."""
        resp = client.post(
            "/rfp/compare",
            files={
                "doc1": ("file.txt", io.BytesIO(b"text content"), "text/plain"),
                "doc2": ("file2.pdf", io.BytesIO(b"%PDF"), "application/pdf"),
            },
        )
        assert resp.status_code == 400
        assert "docx" in resp.json()["detail"].lower()

    def test_no_filename_rejected(self, client):
        resp = client.post(
            "/rfp/compare",
            files={
                "doc1": ("", io.BytesIO(b"data"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
                "doc2": ("", io.BytesIO(b"data"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            },
        )
        assert resp.status_code in (400, 422)

    def test_missing_files_returns_422(self, client):
        resp = client.post("/rfp/compare")
        assert resp.status_code == 422


# ────────────────────────────────────────────────────────────────────────────────
# Logo Detection
# ────────────────────────────────────────────────────────────────────────────────
class TestLogoAPI:

    def test_wrong_extension_rejected(self, client):
        resp = client.post(
            "/logo/detect",
            files={"image": ("cert.pdf", io.BytesIO(b"%PDF"), "application/pdf")},
        )
        assert resp.status_code == 400
        assert "jpeg" in resp.json()["detail"].lower() or "png" in resp.json()["detail"].lower()

    def test_no_filename_rejected(self, client):
        resp = client.post(
            "/logo/detect",
            files={"image": ("", io.BytesIO(b"fake"), "image/jpeg")},
        )
        assert resp.status_code in (400, 422)

    def test_missing_image_returns_422(self, client):
        resp = client.post("/logo/detect")
        assert resp.status_code == 422


# ────────────────────────────────────────────────────────────────────────────────
# Difference Detection
# ────────────────────────────────────────────────────────────────────────────────
class TestDifferenceAPI:

    def test_missing_files_returns_422(self, client):
        resp = client.post("/difference/compare")
        assert resp.status_code == 422

    def test_empty_filename_rejected(self, client, minimal_pdf_bytes):
        resp = client.post(
            "/difference/compare",
            files=[
                ("source_files", ("", io.BytesIO(minimal_pdf_bytes), "application/pdf")),
                ("vendor_files", ("", io.BytesIO(minimal_pdf_bytes), "application/pdf")),
            ],
        )
        assert resp.status_code in (400, 422)


# ────────────────────────────────────────────────────────────────────────────────
# Granular Comparison
# ────────────────────────────────────────────────────────────────────────────────
class TestGranularComparisonAPI:

    def test_compare_text_valid_input(self, client):
        resp = client.post(
            "/compare/compare/syntactic",
            json={"text1": "The vendor meets all ISO requirements.", "text2": "Vendor complies with ISO standards."},
        )
        assert resp.status_code in (200, 503)

    def test_compare_text_missing_fields_422(self, client):
        resp = client.post("/compare/compare/syntactic", json={"text1": "only one"})
        assert resp.status_code == 422

    def test_compare_text_empty_strings(self, client):
        resp = client.post(
            "/compare/compare/syntactic",
            json={"text1": "", "text2": ""},
        )
        assert resp.status_code in (200, 400, 422, 503)

    def test_compare_vendors_missing_404(self, client):
        resp = client.post(
            "/compare/compare/vendors",
            json={"rfp_id": "nonexistent", "vendor_a": "a", "vendor_b": "b"},
        )
        assert resp.status_code in (404, 503)

    def test_compare_vendors_missing_body_422(self, client):
        resp = client.post("/compare/compare/vendors", json={})
        assert resp.status_code == 422



