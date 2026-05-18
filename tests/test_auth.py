"""
test_auth.py — Authentication middleware tests.

Verifies:
- Unauthenticated requests to protected routes → 403
- Wrong key → 403
- Correct key passes auth (may still get 400/422/503 from logic, never 403)
- Public read-only routes return 200/404 without any key (uses DEV_MODE=true client)
- Root endpoint is public

Uses:
  - `auth_client` fixture → DEV_MODE=false, auth enforced
  - `client`      fixture → DEV_MODE=true,  auth bypassed (for public-route tests)
"""
import pytest

import os

CORRECT_KEY = os.getenv("TEST_API_KEY") or os.getenv("BIDCOMPLY_API_KEY", "my-secret-test-key")

PROTECTED_ENDPOINTS = [
    ("POST", "/data/upload",       {"data": {"rfp_id": "r1", "vendor_id": "v1", "document_version": "1"}}),
    ("POST", "/rfp/compare",       {"data": {}}),
    ("POST", "/logo/detect",        {}),
    ("POST", "/compare/compare/syntactic", {"json": {"text1": "a", "text2": "b"}}),
]


class TestAuthEnforcement:
    """All write/processing endpoints must reject requests without a valid key."""

    def test_no_api_key_returns_403(self, auth_client):
        """Every protected endpoint must reject requests with no X-API-Key header."""
        for method, url, kwargs in PROTECTED_ENDPOINTS:
            resp = getattr(auth_client, method.lower())(url, **kwargs)
            assert resp.status_code == 403, (
                f"{method} {url} returned {resp.status_code} instead of 403 "
                f"when no API key was provided"
            )

    def test_wrong_api_key_returns_403(self, auth_client):
        """Wrong API key must be rejected on every protected endpoint."""
        bad_headers = {"X-API-Key": "WRONG-KEY-12345"}
        for method, url, kwargs in PROTECTED_ENDPOINTS:
            resp = getattr(auth_client, method.lower())(url, headers=bad_headers, **kwargs)
            assert resp.status_code == 403, (
                f"{method} {url} returned {resp.status_code} instead of 403 "
                f"when a wrong API key was provided"
            )

    def test_correct_key_passes_auth_guard(self, auth_client):
        """Correct key must pass the auth guard (may still get 400/422/503, never 403)."""
        ok_headers = {"X-API-Key": CORRECT_KEY}
        for method, url, kwargs in PROTECTED_ENDPOINTS:
            resp = getattr(auth_client, method.lower())(url, headers=ok_headers, **kwargs)
            assert resp.status_code != 403, (
                f"{method} {url} returned 403 even with the correct API key"
            )

    def test_public_endpoints_have_no_auth(self, client):
        """Read-only status endpoints must return 200/404/503, never 403 (uses DEV_MODE=true)."""
        resp = client.get("/documents/documents")
        assert resp.status_code in (200, 503), f"Expected 200/503, got {resp.status_code}"

        resp = client.get("/documents/documents/000000000000000000000000/status")
        assert resp.status_code in (400, 404, 503), f"Expected 400/404/503, got {resp.status_code}"

    def test_root_is_public(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "message" in resp.json()
