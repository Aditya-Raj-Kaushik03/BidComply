import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Always load .env from the project root, regardless of cwd (fixes uvicorn subprocess issue)
# override=False → explicitly-set os.environ values (tests, CI, production) take priority over .env
_env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_env_path, override=False)

# Silence Azure SDK's verbose per-chunk HTTP logging (floods terminal on large uploads)
logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(logging.WARNING)
logging.getLogger("azure.storage.blob").setLevel(logging.WARNING)
logging.getLogger("azure.core").setLevel(logging.WARNING)


MONGO_URI = os.getenv("MONGO_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "BidComply")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")
MONGO_TIMEOUT_MS = int(os.getenv("MONGO_TIMEOUT_MS", "5000"))

AZURE_CONNECTION_STRING = os.getenv("AZURE_CONNECTION_STRING")
# We already added BLOB_CONTAINER_NAME down below, so removing AZURE_CONTAINER_NAME

AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_EMBEDDING_MODEL: str = os.getenv("AZURE_EMBEDDING_MODEL", "text-embedding-ada-002")
AZURE_GPT_DEPLOYMENT: str = os.getenv("AZURE_GPT_DEPLOYMENT", "gpt-4")
AZURE_OPENAI_API_VERSION: str = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")

AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT")
AZURE_DOCUMENT_INTELLIGENCE_KEY = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")

HF_TOKEN = os.getenv("HF_TOKEN")

# ── Authentication ────────────────────────────────────────────────────────────
# Set BIDCOMPLY_API_KEY in .env to enforce API key auth on write endpoints.
# If not set and DEV_MODE=true, auth is bypassed with a warning (local dev only).
BIDCOMPLY_API_KEY = os.getenv("BIDCOMPLY_API_KEY")
DEV_MODE = os.getenv("DEV_MODE", "false").lower() == "true"

# ── Open-Source Model Configuration (single source of truth) ──────────────
# Semantic embedding model (SentenceTransformers)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM   = int(os.getenv("EMBEDDING_DIM", "384"))

# Zero-shot page classifier (HuggingFace)
CLASSIFIER_MODEL = os.getenv("CLASSIFIER_MODEL", "typeform/distilbert-base-uncased-mnli")

# Object detection (YOLOv8)
YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", "weights/yolov8n.pt")

# EasyOCR language list (comma-separated, e.g. "en,hi")
_ocr_langs_raw = os.getenv("OCR_LANGUAGES", "en")
OCR_LANGUAGES = [lang.strip() for lang in _ocr_langs_raw.split(",") if lang.strip()]

# ── Runtime Operations & Thresholds ─────────────────────────────────────────
RISK_HIGH_THRESHOLD: float = float(os.getenv("RISK_HIGH_THRESHOLD", "0.85"))
RISK_MEDIUM_THRESHOLD: float = float(os.getenv("RISK_MEDIUM_THRESHOLD", "0.70"))
RISK_LOW_THRESHOLD: float = float(os.getenv("RISK_LOW_THRESHOLD", "0.60"))

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP_RATIO: float = float(os.getenv("CHUNK_OVERLAP_RATIO", "0.15"))

ARABIC_RATIO_THRESHOLD: float = float(os.getenv("ARABIC_RATIO_THRESHOLD", "0.30"))
TRANSLATION_BACKEND: str = os.getenv("TRANSLATION_BACKEND", "local")

# ── GPU / Compute Device ──────────────────────────────────────────────────────
# Set FORCE_CPU=true in .env to disable GPU usage (e.g. debugging, CI)
_force_cpu: bool = os.getenv("FORCE_CPU", "false").lower() == "true"

def _resolve_torch_device() -> str:
    """Return 'cuda' if a GPU is available and not suppressed, else 'cpu'."""
    if _force_cpu:
        return "cpu"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"

TORCH_DEVICE: str = _resolve_torch_device()

CHROMA_COLLECTION_PREFIX: str = os.getenv("CHROMA_COLLECTION_PREFIX", "bidcomply")
BLOB_CONTAINER_NAME: str = os.getenv("BLOB_CONTAINER_NAME", "documents")

# ── OCR & Document Constraints ──────────────────────────────────────────────
KEYWORDS = [
    "ISO 27001",
    "ISO27001"
]
DPI = 300
DEFAULT_OCR_LANGUAGE = "eng"

WEIGHT_SYNTACTIC: float = float(os.getenv("WEIGHT_SYNTACTIC", "0.40"))
WEIGHT_SEMANTIC: float = float(os.getenv("WEIGHT_SEMANTIC", "0.60"))

def validate_config() -> None:
    """Log warnings for any missing critical config values at startup."""
    _log = logging.getLogger("bidcomply.config")
    # GPU / compute device report
    try:
        import torch
        if torch.cuda.is_available() and not _force_cpu:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            _log.info(
                "GPU acceleration ENABLED — device=cuda | %s | VRAM=%.1f GB",
                gpu_name, vram_gb,
            )
        else:
            reason = "FORCE_CPU=true" if _force_cpu else "No CUDA device detected"
            _log.warning("GPU acceleration DISABLED — running on CPU. Reason: %s", reason)
    except ImportError:
        _log.warning("PyTorch not installed — GPU acceleration unavailable.")
    if not MONGO_URI:
        _log.warning("MONGO_URI not set — MongoDB features will be unavailable.")
    if not AZURE_CONNECTION_STRING:
        _log.warning("AZURE_CONNECTION_STRING not set — Blob storage unavailable.")
    if not AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT or not AZURE_DOCUMENT_INTELLIGENCE_KEY:
        _log.warning("Azure Document Intelligence not configured — OCR will use local fallback.")
    if not BIDCOMPLY_API_KEY:
        if DEV_MODE:
            _log.warning(
                "BIDCOMPLY_API_KEY not set. Running in DEV_MODE: auth is bypassed. "
                "Set BIDCOMPLY_API_KEY in .env for production."
            )
        else:
            _log.error(
                "BIDCOMPLY_API_KEY not set and DEV_MODE=false. "
                "All authenticated endpoints will reject every request."
            )

# File size limits
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "10"))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_IMAGE_SIZE_BYTES: int = int(os.getenv("MAX_IMAGE_SIZE_MB", "20")) * 1024 * 1024
MAX_TRANSLATION_CHARS: int = int(os.getenv("MAX_TRANSLATION_CHARS", "50000"))
TOP_K_MAX: int = int(os.getenv("TOP_K_MAX", "20"))
