"""
Document Router — File Type Decomposition.

Routes the input document to the correct processor
based on its file extension (PDF, DOCX, PPTX).

Author: Aditya (ported to modular structure)
"""
import os
from procedures.ingestion.pdf_processor import PDFProcessor
from procedures.ingestion.word_processor import WordProcessor
from procedures.ingestion.ppt_processor import PPTProcessor


class DocumentRouter:
    """Routes a document to the appropriate file-type processor."""

    @staticmethod
    def process(file_path: str) -> dict:
        """
        Process a document by routing it to the correct processor.

        Args:
            file_path: Absolute path to the document file.

        Returns:
            dict: Extracted content including text, tables, metadata.

        Raises:
            ValueError: If the file extension is not supported.
        """
        extension = os.path.splitext(file_path)[1].lower()

        if extension == ".pdf":
            return PDFProcessor().process(file_path)
        elif extension == ".docx":
            return WordProcessor().process(file_path)
        elif extension == ".pptx":
            return PPTProcessor().process(file_path)
        else:
            raise ValueError(f"Unsupported file type: '{extension}'. Supported: .pdf, .docx, .pptx")
