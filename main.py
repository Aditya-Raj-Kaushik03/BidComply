import sys
import os

# Fix for PyTorch CUDA OutOfMemory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

# B2: Rate limiting
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from api.certificate_api import router as rfp_router
from api.translation_api import router as translation_router
from api.image_analysis_api import router as logo_router
from api.difference_api import router as difference_router
from api.upload_api import router as upload_router
from api.document_status_api import router as document_status_router
from api.document_comparison_api import router as granular_comparison_router

from procedures.app_pipelines.worker import start_worker_thread  # type: ignore
from procedures.app_utils.auth import require_api_key  # type: ignore
from procedures.app_config.config import validate_config, MAX_FILE_SIZE_BYTES  # type: ignore

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bidcomply.main")

# Validate env vars at startup — logs warnings, does not crash
validate_config()


# ── B2: Rate Limiter ──────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address, default_limits=["200/minute"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start background worker on startup; nothing special on shutdown."""
    import os as _os
    if not _os.environ.get("PYTEST_CURRENT_TEST"):
        start_worker_thread()
    yield


app = FastAPI(
    title="Document Analysis API",
    description=(
        "API for Document Comparison, Translation, Logo Detection, and Difference Detection.\n\n"
        "**Production startup**: use Gunicorn + Uvicorn workers for CPU parallelism:\n"
        "`gunicorn main:app -w 2 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000`"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# B2: Register rate-limit exception handler
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# ── B13: Server-level body size cap ──────────────────────────────────────────
class LimitUploadSizeMiddleware(BaseHTTPMiddleware):
    """
    B13 fix: Reject requests whose Content-Length header exceeds the configured
    limit before they are buffered. Prevents a 2 GB body from consuming a
    uvicorn worker's read buffer indefinitely.
    """
    def __init__(self, app, max_bytes: int):
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl and int(cl) > self.max_bytes:
            return JSONResponse(
                {"detail": f"Request body too large. Maximum allowed: {self.max_bytes // (1024*1024)} MB."},
                status_code=413,
            )
        return await call_next(request)


# ── B12: Security response headers ────────────────────────────────────────────
class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    B12 fix: Adds defensive HTTP response headers to every response.
    Prevents clickjacking, MIME-sniffing, caching of sensitive responses, etc.
    """
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-XSS-Protection"] = "0"  # modern browsers use CSP instead
        return response


# Register middleware (outermost → innermost: size → security → CORS → app)
app.add_middleware(LimitUploadSizeMiddleware, max_bytes=MAX_FILE_SIZE_BYTES + 65536)
app.add_middleware(SecurityHeadersMiddleware)

# ── B18: CORS — block wildcard in production ──────────────────────────────────
_raw = os.getenv("CORS_ORIGINS", "")
_dev_mode = os.getenv("DEV_MODE", "false").lower() in ("true", "1", "yes")
allow_origins = [o.strip() for o in _raw.split(",") if o.strip()] or ["http://localhost:3000"]

if "*" in allow_origins and not _dev_mode:
    logger.error(
        "B18: CORS_ORIGINS=* is not allowed when DEV_MODE=false. "
        "Falling back to http://localhost:3000 to prevent CSRF exposure."
    )
    allow_origins = ["http://localhost:3000"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Protected write / processing routes (require X-API-Key) ──────────────────
_auth = [Depends(require_api_key)]

app.include_router(document_status_router,   prefix="/documents", tags=["Document Status"],               dependencies=_auth)
app.include_router(upload_router,            prefix="/data",      tags=["Data Upload & Preprocessing"],   dependencies=_auth)
app.include_router(rfp_router,               prefix="/rfp",       tags=["RFP Comparison"],                dependencies=_auth)
app.include_router(translation_router,       prefix="/translation", tags=["Translation"],                 dependencies=_auth)
app.include_router(logo_router,              prefix="/logo",      tags=["Logo Validation"],               dependencies=_auth)
app.include_router(difference_router,        prefix="/difference", tags=["Difference Detection"],         dependencies=_auth)
app.include_router(granular_comparison_router, prefix="/compare", tags=["Granular Comparison"],           dependencies=_auth)


@app.get("/")
def read_root():
    return {"message": "Welcome to the Document Analysis API. Visit /docs for Swagger UI."}


def _fix_file_upload_schema(schema: dict) -> None:
    """
    Walk the OpenAPI schema and ensure every UploadFile array property
    in multipart/form-data component schemas has format:binary set.
    Without this, Swagger UI renders file fields as plain text inputs.
    """
    components = schema.get("components", {}).get("schemas", {})

    def _patch_props(props: dict) -> None:
        for prop in props.values():
            if prop.get("type") == "array":
                items = prop.setdefault("items", {})
                if items.get("type") == "string" or not items.get("format"):
                    items["type"] = "string"
                    items["format"] = "binary"
            if "anyOf" in prop:
                for sub in prop["anyOf"]:
                    if sub.get("type") == "string":
                        sub["format"] = "binary"

    for path_data in schema.get("paths", {}).values():
        for operation in path_data.values():
            if not isinstance(operation, dict):
                continue
            content = operation.get("requestBody", {}).get("content", {})
            multipart = content.get("multipart/form-data", {})
            props = multipart.get("schema", {}).get("properties", {})
            if props:
                _patch_props(props)
            ref = multipart.get("schema", {}).get("$ref", "")
            if ref.startswith("#/components/schemas/"):
                comp_name = ref[len("#/components/schemas/"):]
                comp = components.get(comp_name, {})
                _patch_props(comp.get("properties", {}))

    for comp_name, comp in components.items():
        if comp_name.startswith("Body_"):
            _patch_props(comp.get("properties", {}))


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    from fastapi.openapi.utils import get_openapi
    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    _fix_file_upload_schema(schema)
    app.openapi_schema = schema
    return schema


app.openapi = custom_openapi  # type: ignore
