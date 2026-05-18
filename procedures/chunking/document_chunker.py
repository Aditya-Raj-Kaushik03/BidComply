"""
Chunking & Vectorization Section.

Consolidates:
- Document Chunking (Recursive, Table-Aware, Semantic)
- Table Extraction (Camelot/Tabula/PyMuPDF)
- Local Search/Retrieval
- ChromaDB Vector Indexing
- Embedding Generation (Sentence-Transformers)
"""

import os
import uuid
import re
import threading
import tiktoken
import fitz  # PyMuPDF
import logging
from typing import List, Dict, Optional, Any, Tuple

try:
    from nltk.tokenize import sent_tokenize as _nltk_sent_tokenize
    import nltk
    # Download tokenizer data if not already present (no-op if already downloaded)
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab', quiet=True)
    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False

from procedures.app_models.schemas import ChunkResult

logger = logging.getLogger(__name__)

# A10 fix: module-level lock guards all ChromaDB write operations.
# ChromaDB's internal SQLite metadata store gets 'database is locked' errors
# when the background worker and the RAG API call upsert_chunks concurrently.
# Read operations (query) don't need the lock.
_chroma_lock = threading.Lock()



class TableExtractionResult:
    def __init__(self, page_num, table_idx, columns, data, html):
        self.page_number = page_num
        self.table_index = table_idx
        self.columns = columns
        self.data = data
        self.html = html


class TextHandler:
    """
    Unified handler for Text processing, Chunking, and Vector Search.
    """
    def __init__(self, collection_name: str = "bidcomply_chunks", model_encoding: str = "cl100k_base"):
        self.collection_name = collection_name
        self.persist_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
        self._chroma_client = None
        self._collection = None
        
        # Tokenizer setup
        try:
            self.tokenizer = tiktoken.get_encoding(model_encoding)
        except Exception:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

        # Chunking configuration
        self.CHUNK_SIZE = 500       # Target tokens per chunk
        self.OVERLAP_RATIO = 0.15   # 15% overlap
        self.OVERLAP_TOKENS = int(self.CHUNK_SIZE * self.OVERLAP_RATIO)

    # --- Embedding Logic (formerly embedding_service.py) ---
    def generate_embedding(self, text: str) -> Optional[List[float]]:
        from procedures.difference_detection.semantic_diff import get_embedding
        if not text.strip(): return None
        try:
            return get_embedding(text)
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            return None

    # --- Vector Index Logic (formerly vector_index_service.py) ---
    def _get_collection(self):
        if self._collection: return self._collection
        import chromadb
        from chromadb.config import Settings
        os.makedirs(self.persist_dir, exist_ok=True)
        self._chroma_client = chromadb.PersistentClient(path=self.persist_dir, settings=Settings(anonymized_telemetry=False))
        self._collection = self._chroma_client.get_or_create_collection(name=self.collection_name, metadata={"hnsw:space": "cosine"})
        return self._collection

    def upsert_chunks(self, chunks_data: List[Dict[str, Any]]) -> int:
        col = self._get_collection()
        if not col or not chunks_data: return 0
        
        ids, embeddings, documents, metadatas = [], [], [], []
        for doc in chunks_data:
            if not doc.get("embedding"): continue
            ids.append(doc["id"])
            embeddings.append(doc["embedding"])
            documents.append(doc.get("text_content", ""))
            metadatas.append({
                "document_id": doc.get("document_id") or "",
                "rfp_id": doc.get("rfp_id") or "",
                "vendor_id": doc.get("vendor_id") or "",
                "section_type": doc.get("section_type") or "body",
                "page_range": doc.get("page_range") or "",
                "section_header": doc.get("section_header") or "",
            })
        
        if ids:
            # A10 fix: lock prevents concurrent upsert from worker+RAG causing
            # ChromaDB SQLite 'database is locked' metadata corruption.
            with _chroma_lock:
                col.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
            return len(ids)
        return 0

    def search(self, query: str, top_k: int = 5, where: Optional[Dict] = None) -> List[Dict]:
        query_vec = self.generate_embedding(query)
        col = self._get_collection()
        if not col or not query_vec: return []
        
        results = col.query(query_embeddings=[query_vec], n_results=top_k, where=where, include=["documents", "metadatas", "distances"])
        output = []
        for j in range(len(results["ids"][0])):
            output.append({
                "id": results["ids"][0][j],
                "text": results["documents"][0][j],
                "metadata": results["metadatas"][0][j],
                "distance": results["distances"][0][j],
            })
        return output

    # --- Table Extraction Logic (formerly chunking_service.py) ---
    def extract_tables(self, document_id: str, document_path: str) -> List[TableExtractionResult]:
        tables = []
        try:
            doc = fitz.open(document_path)
            for page_num, page in enumerate(doc):
                tab_finder = page.find_tables()
                if tab_finder.tables:
                    for i, table in enumerate(tab_finder.tables):
                        extracted = table.extract()
                        if not extracted: continue
                        columns = extracted[0] if len(extracted) > 0 else []
                        data = extracted[1:] if len(extracted) > 1 else []
                        html = table.to_pandas().to_html() if hasattr(table, "to_pandas") else ""
                        tables.append(TableExtractionResult(
                            page_num=page_num + 1,
                            table_idx=i,
                            columns=columns,
                            data=data,
                            html=html
                        ))
            doc.close()
            return tables
        except Exception as e:
            logger.error(f"Table extraction failed: {e}")
            return []

    # --- Advanced Chunking Logic (formerly chunking_service.py) ---
    def create_chunks_from_file(self, document_id: str, document_path: str) -> List[ChunkResult]:
        chunks = []
        try:
            doc = fitz.open(document_path)
            font_stats = self._analyze_fonts(doc)
            if not font_stats:
                doc.close()
                return []

            sections = self._extract_sections(doc, font_stats['body_size'], font_stats['heading_tiers'])
            for section in sections:
                section_chunks = self._chunk_section(document_id, section)
                chunks.extend(section_chunks)
            doc.close()
            return chunks
        except Exception as e:
            logger.error(f"Chunking failed: {e}")
            return []

    def create_chunks_from_text(
        self,
        document_id: str,
        text: str,
        section_header: str = "body",
        page_start: int = 1,
        page_end: int = 1,
        section_type: str = "body",
    ) -> List[ChunkResult]:
        """
        Chunk a plain-text string using the same tiktoken-based pipeline
        used for PDFs (sentence splitting → sliding window fallback).
        Used for DOCX / PPTX / TXT non-PDF documents.
        """
        if not text or not text.strip():
            return []
        section = {
            "heading": section_header,
            "level": "body",
            "text_blocks": [text],
            "page_start": page_start,
            "page_end": page_end,
            "section_type": section_type,
        }
        return self._chunk_section(document_id, section)


    def _analyze_fonts(self, doc) -> Optional[Dict]:
        font_counts = {}
        for page in doc:
            blocks = page.get_text("dict")["blocks"]
            for b in blocks:
                if b['type'] == 0:
                    for line in b["lines"]:
                        for span in line["spans"]:
                            text = span["text"].strip()
                            if not text: continue
                            size = round(span["size"], 1)
                            font_counts[size] = font_counts.get(size, 0) + len(text)
        if not font_counts: return None
        sorted_fonts = sorted(font_counts.items(), key=lambda x: x[1], reverse=True)
        body_size = sorted_fonts[0][0]
        heading_sizes = sorted([s for s in font_counts.keys() if s > body_size * 1.05], reverse=True)
        heading_tiers = {size: f"H{idx + 1}" for idx, size in enumerate(heading_sizes[:3])}
        return {'body_size': body_size, 'heading_tiers': heading_tiers}

    def _extract_sections(self, doc, body_font_size: float, heading_tiers: Dict) -> List[Dict]:
        sections = []
        current_section = {'heading': 'General', 'level': 'body', 'text_blocks': [], 'page_start': 1, 'page_end': 1, 'section_type': 'body'}

        for page_num, page in enumerate(doc):
            page_number = page_num + 1
            blocks = page.get_text("dict")["blocks"]
            blocks.sort(key=lambda b: b["bbox"][1])
            for b in blocks:
                if b['type'] != 0: continue
                block_text, is_heading, heading_level = "", False, None
                for line in b["lines"]:
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if not text: continue
                        size = round(span["size"], 1)
                        if size in heading_tiers:
                            is_heading, heading_level = True, heading_tiers[size]
                        block_text += text + " "
                
                block_text = block_text.strip()
                if not block_text: continue
                
                if is_heading:
                    if current_section['text_blocks']: sections.append(current_section)
                    current_section = {'heading': block_text, 'level': heading_level or 'H1', 'text_blocks': [], 'page_start': page_number, 'page_end': page_number, 'section_type': 'heading'}
                else:
                    current_section['text_blocks'].append(block_text)
                    current_section['page_end'] = page_number
        if current_section['text_blocks']: sections.append(current_section)
        return sections

    def _chunk_section(self, doc_id: str, section: Dict) -> List[ChunkResult]:
        full_text = "\n".join(section['text_blocks'])
        if not full_text.strip(): return []
        if self._count_tokens(full_text) <= self.CHUNK_SIZE:
            return [self._create_chunk_obj(doc_id, full_text, section['heading'], section['page_start'], section['page_end'], section['section_type'])]
        
        sentence_chunks = self._sentence_chunking(full_text, section)
        if sentence_chunks:
            return [self._create_chunk_obj(doc_id, text, section['heading'], section['page_start'], section['page_end'], s_type) for text, s_type in sentence_chunks]

        sub_chunks = self._sliding_window(full_text, self.CHUNK_SIZE, self.OVERLAP_TOKENS)
        return [self._create_chunk_obj(doc_id, text, section['heading'], section['page_start'], section['page_end'], section['section_type']) for text in sub_chunks]

    def _sentence_chunking(self, text: str, section: Dict) -> Optional[List[Tuple[str, str]]]:
        # Bug #27 fix: use NLTK sent_tokenize which correctly handles abbreviations
        # like 'Dr. Smith', 'U.S.A. policy', etc. Falls back to regex if NLTK unavailable.
        if _NLTK_AVAILABLE:
            try:
                sentences = _nltk_sent_tokenize(text)
            except Exception:
                sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        else:
            sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)

        if len(sentences) <= 1: return None
        chunks, current_chunk_sentences, current_tokens = [], [], 0
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence: continue
            sent_tokens = self._count_tokens(sentence)
            if current_tokens + sent_tokens > self.CHUNK_SIZE and current_chunk_sentences:
                chunks.append((" ".join(current_chunk_sentences), section['section_type']))
                overlap_sentences, overlap_tokens = [], 0
                for s in reversed(current_chunk_sentences):
                    s_tokens = self._count_tokens(s)
                    if overlap_tokens + s_tokens > self.OVERLAP_TOKENS: break
                    overlap_sentences.insert(0, s)
                    overlap_tokens += s_tokens
                current_chunk_sentences, current_tokens = overlap_sentences + [sentence], overlap_tokens + sent_tokens
            else:
                current_chunk_sentences.append(sentence)
                current_tokens += sent_tokens
        if current_chunk_sentences: chunks.append((" ".join(current_chunk_sentences), section['section_type']))
        return chunks

    def _create_chunk_obj(self, doc_id: str, text: str, section: str, page_start: int, page_end: int, section_type: str) -> ChunkResult:
        return ChunkResult(chunk_id=str(uuid.uuid4()), document_id=doc_id, section=section, text=text.strip(), start_index=0, end_index=len(text), page_start=page_start, page_end=page_end, section_type=section_type)

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _sliding_window(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        tokens = self.tokenizer.encode(text)
        chunks, i = [], 0
        while i < len(tokens):
            chunks.append(self.tokenizer.decode(tokens[i: i + chunk_size]))
            i += (chunk_size - overlap)
            if i + chunk_size > len(tokens) and i < len(tokens):
                chunks.append(self.tokenizer.decode(tokens[i:]))
                break
        return chunks
