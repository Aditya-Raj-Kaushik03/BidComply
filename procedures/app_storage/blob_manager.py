import re
import logging
from azure.storage.blob import BlobServiceClient
from procedures.app_config.config import AZURE_CONNECTION_STRING, BLOB_CONTAINER_NAME

logger = logging.getLogger(__name__)


def _scrub_azure(msg: str) -> str:
    """B8: Redact AccountKey values from Azure connection-string error messages."""
    return re.sub(r"AccountKey=[^;]+", "AccountKey=***REDACTED***", str(msg))

container_client = None

def initialize_blob_client():
    global container_client
    if not AZURE_CONNECTION_STRING:
        logger.error("AZURE_CONNECTION_STRING not set — blob storage unavailable")
        return
    try:
        service = BlobServiceClient.from_connection_string(AZURE_CONNECTION_STRING)
        container_client = service.get_container_client(BLOB_CONTAINER_NAME)
        try:
            container_client.create_container()
        except Exception as ce:
            if "ContainerAlreadyExists" not in str(ce) and getattr(ce, "error_code", None) != "ContainerAlreadyExists":
                raise
        logger.info("Azure Blob Storage initialized: container=%s", BLOB_CONTAINER_NAME)
    except Exception as e:
        # B8 fix: scrub credentials before logging
        logger.error("Failed to initialize blob storage: %s", _scrub_azure(e))
        # Optionally raise if we want app to crash on bad connection string
        # raise

initialize_blob_client()

def get_blob_container():
    return container_client
