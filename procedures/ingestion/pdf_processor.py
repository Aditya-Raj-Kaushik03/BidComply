"""
PDF Processor — PDF document text and table extraction.

Handles both digital (selectable text) and scanned PDFs.
For scanned pages, falls back to the Tesseract OCR engine.

Author: Aditya (ported to modular structure)
"""
import fitz  # PyMuPDF
from procedures.ingestion.entity_extractor import extract_entities
from procedures.ingestion.ocr_extractor import run_ocr_on_bytes


class PDFProcessor:
    """Extracts text and entities from PDF documents."""

    def process(self, file_path: str) -> dict:
        """
        Process a PDF file.

        Args:
            file_path: Absolute path to the PDF file.

        Returns:
            dict: Extracted entities, text, tables and metadata.
        """
        with open(file_path, "rb") as f:
            pdf_bytes = f.read()

        full_text = run_ocr_on_bytes(pdf_bytes, use_azure=True)
        return extract_entities(full_text, file_path)
