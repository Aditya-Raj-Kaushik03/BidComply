# ingest_and_chunk.py
import re
import os
from docx import Document
from pypdf import PdfReader

def normalize_text(t: str) -> str:
    """Normalize text by removing extra whitespace and converting to lowercase."""
    if not t:
        return ""
    t = t.replace('\r', ' ').replace('\n', ' ')
    t = ' '.join(t.split())  # collapse whitespace
    return t.strip().lower()

def read_docx(path):
    """Extract text from a DOCX file."""
    try:
        doc = Document(path)
        paragraphs = [p.text for p in doc.paragraphs if p.text and p.text.strip()]
        return '\n'.join(paragraphs)
    except Exception as e:
        print(f"Error reading DOCX {path}: {e}")
        return ""

def read_pdf(path):
    """Extract text from a PDF file."""
    try:
        reader = PdfReader(path)
        pages = []
        for p in reader.pages:
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")  # scanned pages: OCR would be needed
        return '\n'.join(pages)
    except Exception as e:
        print(f"Error reading PDF {path}: {e}")
        return ""

def auto_read(path):
    """Automatically read text based on file extension."""
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return ""
        
    ext = os.path.splitext(path)[1].lower()
    if ext in ['.docx', '.doc']:
        return read_docx(path)
    elif ext in ['.pdf']:
        return read_pdf(path)
    else:
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        except Exception as e:
            print(f"Error reading file {path}: {e}")
            return ""

def chunk_text(text, max_words=200, overlap_words=30):
    """Chunk text into sliding windows of words."""
    if not text:
        return []
        
    words = text.split()
    chunks = []
    i = 0
    n = len(words)
    
    if n == 0:
        return []
        
    # If text is shorter than max_words, return it as one chunk
    if n <= max_words:
        return [' '.join(words)]
        
    while i < n:
        chunk_words = words[i:i+max_words]
        chunk_text = ' '.join(chunk_words)
        chunks.append(chunk_text)
        # Advance by stride (max_words - overlap)
        step = max(1, max_words - overlap_words) 
        i += step
        
        # Avoid infinite loops or getting stuck at the end
        if i >= n:
            break
            
    return chunks

if __name__ == "__main__":
    # quick test
    import sys
    if len(sys.argv) > 1:
        p = sys.argv[1]
        txt = auto_read(p)
        print("Sample:", txt[:300])
        print("Chunks:", len(chunk_text(normalize_text(txt))))
    else:
        print("Usage: python ingest_and_chunk.py <file_path>")
