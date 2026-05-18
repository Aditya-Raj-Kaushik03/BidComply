"""
conftest.py — Shared pytest fixtures for the BidComply test suite.

Auth bypass logic in auth.py:
  - If BIDCOMPLY_API_KEY is EMPTY and DEV_MODE=true  → bypass (no key needed)
  - If BIDCOMPLY_API_KEY is SET                       → enforce key match

session `client`:
  BIDCOMPLY_API_KEY="" + DEV_MODE="true"  → auth fully bypassed, no headers needed
  Use for: endpoint validation, upload, document status, etc.

`auth_client`:
  BIDCOMPLY_API_KEY=os.getenv("TEST_API_KEY") + DEV_MODE="false" → fully enforced
  Use for: test_auth.py enforcement tests only
"""
import io
import os
import pytest
from unittest.mock import MagicMock, patch

# sys.path.insert removed — pytest handles path resolution automatically (P5.4)

# Canonical API key — uses TEST_API_KEY if set, falls back to BIDCOMPLY_API_KEY from .env.
# If neither is set, fall back to "my-secret-test-key" so that test_auth.py's CORRECT_KEY
# (which also defaults to "my-secret-test-key") matches the auth_client fixture's key.
API_KEY = os.getenv("TEST_API_KEY") or os.getenv("BIDCOMPLY_API_KEY", "") or "my-secret-test-key"
if not os.getenv("TEST_API_KEY") and not os.getenv("BIDCOMPLY_API_KEY"):
    import warnings
    # B21 fix: mask the key value in CI logs — show only first 3 chars.
    _masked = "my-secret-test-key"[:3] + "***"
    warnings.warn(
        f"Neither TEST_API_KEY nor BIDCOMPLY_API_KEY is set — "
        f"auth_client fixture using fallback key '{_masked}' (set TEST_API_KEY to override).",
        stacklevel=1,
    )

# ── Shared mock objects ───────────────────────────────────────────────────────
# Return JSON-serializable values so document list endpoint doesn't 500
_mock_cursor = MagicMock()
_mock_cursor.sort.return_value = _mock_cursor
_mock_cursor.skip.return_value = _mock_cursor
_mock_cursor.limit.return_value = _mock_cursor
_mock_cursor.__iter__.return_value = iter([])

_mock_collection = MagicMock()
_mock_collection.find_one.return_value        = None
_mock_collection.count_documents.return_value = 0
_mock_collection.find.return_value            = _mock_cursor
_mock_collection.insert_one.return_value      = MagicMock(inserted_id="507f1f77bcf86cd799439011")

_mock_db              = MagicMock()
_mock_container_client = MagicMock()
_mock_container_client.upload_blob.return_value = None


def _make_client(env_overrides: dict):
    """
    Build a TestClient with MongoDB + Azure patched offline,
    and os.environ overridden via patch.dict so auth.py's os.getenv() sees them.
    """
    import procedures.app_repositories.database as db_module
    import procedures.app_storage.blob_manager  as blob_module

    active_patches = [
        patch.object(db_module,   "documents_collection", _mock_collection),
        patch.object(db_module,   "db",                   _mock_db),
        patch.object(blob_module, "container_client",     _mock_container_client),
        # patch.dict with clear=False merges overrides into os.environ
        patch.dict(os.environ, env_overrides, clear=False),
    ]
    for p in active_patches:
        p.start()

    from fastapi.testclient import TestClient
    import importlib
    import main as main_module
    importlib.reload(main_module)
    c = TestClient(main_module.app)
    return c, active_patches


@pytest.fixture(scope="session")
def client():
    """
    Session-scoped TestClient with auth completely bypassed.
    BIDCOMPLY_API_KEY is cleared → auth.py takes the DEV_MODE bypass path.
    """
    # Clear BIDCOMPLY_API_KEY so auth.py's bypass path (DEV_MODE=true, no key set) is taken
    env = {"DEV_MODE": "true", "BIDCOMPLY_API_KEY": ""}
    c, patches = _make_client(env)
    with c:
        yield c
    for p in patches:
        p.stop()


@pytest.fixture
def auth_client():
    """
    Per-test TestClient with full auth enforcement.
    DEV_MODE=false + real API key → require_api_key enforces the header.
    """
    env = {"DEV_MODE": "false", "BIDCOMPLY_API_KEY": API_KEY}
    c, patches = _make_client(env)
    with c:
        yield c
    for p in patches:
        p.stop()


@pytest.fixture
def mock_mongo():
    _mock_collection.reset_mock(return_value=True, side_effect=True)
    _mock_collection.find_one.return_value        = None
    _mock_collection.count_documents.return_value = 0
    _mock_cursor.__iter__.return_value            = iter([])
    _mock_collection.find.return_value            = _mock_cursor
    return _mock_collection


# ── File content fixtures ─────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def minimal_pdf_bytes():
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type /Catalog /Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type /Pages /Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type /Page /MediaBox[0 0 3 3]>>endobj\n"
        b"xref\n0 4\n0000000000 65535 f\n"
        b"trailer<</Size 4 /Root 1 0 R>>\nstartxref\n9\n%%EOF\n"
    )


@pytest.fixture(scope="session")
def minimal_docx_bytes():
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml",
            '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>')
        zf.writestr("_rels/.rels",
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>')
        zf.writestr("word/document.xml",
            '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>Hello BidComply</w:t></w:r></w:p></w:body></w:document>')
    return buf.getvalue()
