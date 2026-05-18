import re
import threading
from pymongo import MongoClient
from procedures.app_config.config import (
    MONGO_URI, DATABASE_NAME, COLLECTION_NAME,
    AZURE_CONNECTION_STRING, BLOB_CONTAINER_NAME,
    MONGO_TIMEOUT_MS
)


def _scrub_uri(msg: str) -> str:
    """B9: Remove credentials from MongoDB URIs before logging."""
    return re.sub(r"mongodb(?:\+srv)?://[^@]+@", "mongodb://***@", str(msg))

# ─── Lazy MongoDB Connection ───────────────────────────────────────────────
# The MongoClient is initialised in a background daemon thread so that uvicorn
# is never blocked by slow SRV/TXT DNS resolution (a common Atlas issue on
# restricted networks).  All public accessors call get_db() / get_documents_collection()
# which always read the live module globals set by the thread.

_mongo_client = None
db = None
documents_collection = None
_mongo_ready = threading.Event()   # set once connection attempt completes (success OR fail)


def _connect_mongo():
    """Run in a daemon thread – sets module-level db / documents_collection."""
    global _mongo_client, db, documents_collection
    if not MONGO_URI:
        print("[WARN] MONGO_URI not set — MongoDB features will be unavailable.")
        _mongo_ready.set()
        return
    try:
        # B20 fix: majority write concern + journaled writes prevent silent data
        # loss on Atlas primary failover between a write and its acknowledgment.
        client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=MONGO_TIMEOUT_MS,
            connectTimeoutMS=MONGO_TIMEOUT_MS,
            socketTimeoutMS=MONGO_TIMEOUT_MS,
            w="majority",
            journal=True,
            retryWrites=True,
        )
        client.admin.command("ping")
        _mongo_client = client
        db = client[DATABASE_NAME]
        documents_collection = db[COLLECTION_NAME]

        # Bug #4 fix: ensure MongoDB indexes exist so watch_mongodb_inserts
        # never performs a full collection scan, and RFP/vendor queries are fast.
        try:
            documents_collection.create_index([("status", 1)], background=True)
            documents_collection.create_index(
                [("rfpId", 1), ("vendorId", 1)], background=True
            )
            documents_collection.create_index([("uploadedAt", -1)], background=True)
            db["comparison_jobs"].create_index([("status", 1)], background=True)
            print("[OK] MongoDB indexes ensured.")
        except Exception as idx_err:
            print(f"[WARN] Index creation skipped: {idx_err}")

        print("[OK] MongoDB connected.")
    except Exception as e:
        print(f"[WARN] MongoDB connection failed: {e}. Starting in demo mode.")
        _mongo_client = None
        db = None
        documents_collection = None
    finally:
        _mongo_ready.set()


# Kick off the connection attempt immediately, but non-blocking.
_t = threading.Thread(target=_connect_mongo, name="mongo-init", daemon=True)
_t.start()


# ─── Public Accessors ─────────────────────────────────────────────────────

def get_db():
    """Return the live database handle (None if not yet connected / unavailable)."""
    return db

def get_documents_collection():
    """Return the live collection handle (None if not yet connected / unavailable)."""
    return documents_collection

def wait_for_db(timeout_s: float = 5.0):
    """
    Block until the background connection thread finishes (or timeout elapses).
    Returns (db, documents_collection) — either live handles or (None, None).

    API endpoints should call this instead of caching the module-level names at
    import time, which would always capture the initial None placeholders.
    """
    _mongo_ready.wait(timeout=timeout_s)
    return db, documents_collection


async def wait_for_db_async(timeout_s: float = 5.0):
    """
    A3 fix: non-blocking async wrapper around wait_for_db.
    API async route handlers must use this so they don't park the uvicorn
    event loop thread while waiting for the MongoDB daemon thread.
    """
    import asyncio
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, wait_for_db, timeout_s)
