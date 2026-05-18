"""
Entity Extractor — Document metadata and text output builder.

Constructs a standardized output dict with metadata and full text
for all document types processed by the ingestion layer.

Author: Aditya (ported to modular structure)
"""
import os
from datetime import datetime, timezone


def extract_entities(text: str, file_path: str) -> dict:
    """
    Build a standardized entity extraction result.

    Args:
        text:      Full extracted text from the document.
        file_path: Path to the original document.

    Returns:
        dict: Metadata and document_full_text fields.
    """
    return {
        "metadata": {
            "file_name": os.path.basename(file_path),
            "processed_at": datetime.now(timezone.utc).isoformat(),
        },
        "document_full_text": text,
    }
