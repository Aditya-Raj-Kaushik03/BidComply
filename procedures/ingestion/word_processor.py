"""
Word Processor — DOCX document text and table extraction.

Extracts paragraphs, tables, and entities from Microsoft Word documents.

Author: Aditya (ported to modular structure)
"""
from docx import Document
from procedures.ingestion.entity_extractor import extract_entities


class WordProcessor:
    """Extracts text, tables and entities from DOCX documents."""

    def process(self, file_path: str) -> dict:
        """
        Process a Word (.docx) file.

        Args:
            file_path: Absolute path to the DOCX file.

        Returns:
            dict: Extracted entities, text, and tables.
        """
        doc = Document(file_path)
        raw_text_parts = []
        tables = []

        # Extract paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                raw_text_parts.append(para.text.strip())

        # Extract tables
        for table_index, table in enumerate(doc.tables, start=1):
            table_data = []
            for row in table.rows:
                row_data = []
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        raw_text_parts.append(cell_text)
                    row_data.append(cell_text)
                table_data.append(row_data)
            tables.append({"table_id": table_index, "rows": table_data})

        raw_text = "\n".join(raw_text_parts)
        result = extract_entities(raw_text, file_path)
        result["tables"] = tables
        return result
