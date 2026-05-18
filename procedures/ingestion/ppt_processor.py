"""
PPT Processor — PowerPoint document text and table extraction.

Extracts slide text, shapes, and tables from PPTX files.

Author: Aditya (ported to modular structure)
"""
from pptx import Presentation
from procedures.ingestion.entity_extractor import extract_entities


class PPTProcessor:
    """Extracts text, tables, and entities from PPTX documents."""

    def process(self, file_path: str) -> dict:
        """
        Process a PowerPoint (.pptx) file.

        Args:
            file_path: Absolute path to the PPTX file.

        Returns:
            dict: Extracted entities, text, and tables per slide.
        """
        prs = Presentation(file_path)
        raw_text_parts = []
        tables = []

        for slide_number, slide in enumerate(prs.slides, start=1):
            for shape in slide.shapes:
                # Extract text from shapes
                if hasattr(shape, "text") and shape.text.strip():
                    raw_text_parts.append(shape.text.strip())

                # Extract tables from shapes
                if shape.has_table:
                    table_data = []
                    for row in shape.table.rows:
                        row_data = []
                        for cell in row.cells:
                            cell_text = cell.text.strip()
                            if cell_text:
                                raw_text_parts.append(cell_text)
                            row_data.append(cell_text)
                        table_data.append(row_data)
                    tables.append({"slide_number": slide_number, "rows": table_data})

        raw_text = "\n".join(raw_text_parts)
        result = extract_entities(raw_text, file_path)
        result["tables"] = tables
        return result
