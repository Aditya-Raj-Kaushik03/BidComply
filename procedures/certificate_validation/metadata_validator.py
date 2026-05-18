import os
from pypdf import PdfReader
from docx import Document

def get_document_metadata(file_path):
    """Extract metadata from PDF or DOCX files."""
    metadata = {
        "author": "Unknown",
        "last_modified_by": "Unknown",
        "created": "Unknown",
        "modified": "Unknown",
        "title": "Unknown",
        "full_path": file_path,
        "filename": os.path.basename(file_path)
    }
    
    if not os.path.exists(file_path):
        return metadata

    ext = os.path.splitext(file_path)[1].lower()
    
    try:
        if ext == '.pdf':
            reader = PdfReader(file_path)
            meta = reader.metadata
            if meta:
                metadata["author"] = meta.get('/Author', "Unknown")
                metadata["created"] = meta.get('/CreationDate', "Unknown")
                metadata["modified"] = meta.get('/ModDate', "Unknown")
                metadata["title"] = meta.get('/Title', "Unknown")
        
        elif ext in ['.docx', '.doc']:
            doc = Document(file_path)
            props = doc.core_properties
            metadata["author"] = props.author if hasattr(props, 'author') and props.author else "Unknown"
            metadata["last_modified_by"] = props.last_modified_by if hasattr(props, 'last_modified_by') and props.last_modified_by else "Unknown"
            metadata["created"] = str(props.created) if hasattr(props, 'created') and props.created else "Unknown"
            metadata["modified"] = str(props.modified) if hasattr(props, 'modified') and props.modified else "Unknown"
            metadata["title"] = props.title if hasattr(props, 'title') and props.title else "Unknown"
            
    except Exception as e:
        print(f"Error extracting metadata from {file_path}: {e}")
        
    return metadata

def validate_metadata(meta1, meta2):
    """Compare metadata between two documents and flag potential issues."""
    mismatches = []
    
    # Check Author
    if meta1["author"].lower() != meta2["author"].lower() and meta1["author"] != "Unknown" and meta2["author"] != "Unknown":
        mismatches.append({
            "field": "Author",
            "val1": meta1["author"],
            "val2": meta2["author"],
            "severity": "MEDIUM"
        })
        
    # Check Title
    if meta1["title"].lower() != meta2["title"].lower() and meta1["title"] != "Unknown" and meta2["title"] != "Unknown":
        mismatches.append({
            "field": "Title",
            "val1": meta1["title"],
            "val2": meta2["title"],
            "severity": "LOW"
        })

    # Check for major Date discrepancies (e.g., Created Date)
    # This is a basic string comparison; for more robust check, parse to datetime
    if meta1["created"] != "Unknown" and meta2["created"] != "Unknown":
        # Extract date part if possible (simple heuristic)
        d1 = meta1["created"][:10] if len(meta1["created"]) >= 10 else meta1["created"]
        d2 = meta2["created"][:10] if len(meta2["created"]) >= 10 else meta2["created"]
        if d1 != d2:
            mismatches.append({
                "field": "Created Date",
                "val1": d1,
                "val2": d2,
                "severity": "INFO"
            })
            
    return mismatches

if __name__ == "__main__":
    print("Metadata extraction helper updated.")


def build_metadata_response(vendor_meta: dict, rfp_meta: dict) -> dict:
    """Backward-compatible wrapper. Validates vendor metadata against RFP metadata."""
    issues = validate_metadata(vendor_meta, rfp_meta)
    return {"validation_issues": issues, "passed": len(issues) == 0}
