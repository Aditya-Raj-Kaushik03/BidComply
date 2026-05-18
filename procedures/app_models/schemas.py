from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field
from uuid import UUID, uuid4
from datetime import datetime

# --- Base Models ---

class BaseResponse(BaseModel):
    status: str
    message: Optional[str] = None

# --- Analysis Models ---

class ImageMetadata(BaseModel):
    image_id: str
    page_number: int
    image_path: str
    document_id: str

class ChartDetectionResult(BaseModel):
    image_id: str
    is_chart: bool
    processed_image_path: Optional[str] = None

class ImageAnalysisResult(BaseModel):
    image_id: str
    detected_objects: List[str] = []
    detected_logos: List[str] = []
    caption: Optional[str] = None
    text: Optional[str] = None
    confidence_score: float = 0.0

class ChunkResult(BaseModel):
    chunk_id: str
    document_id: str
    section: Optional[str] = None
    text: str
    start_index: int
    end_index: int
    page_start: int = 0
    page_end: int = 0
    section_type: str = "body"

# --- API Request/Response Models ---

class ProcessDocumentRequest(BaseModel):
    document_url: str

class ProcessDocumentResponse(BaseResponse):
    document_id: str
    images_processed: int
    chunks_created: int
    tables_extracted: int = 0
    chunks_indexed: int = 0
    details: Optional[Dict[str, Any]] = None

class ChunkResponseItem(BaseModel):
    text: str
    rfp_id: Optional[str] = None
    vendor_id: Optional[str] = None
    section: Optional[str] = None
    page_range: Optional[str] = None
    distance: float

class RAGRequest(BaseModel):
    query: str
    rfp_id: Optional[str] = None
    vendor_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)

class RAGResponse(BaseResponse):
    answer: str
    sources: List[ChunkResponseItem]

class SearchRequest(BaseModel):
    query: str
    rfp_id: Optional[str] = None
    vendor_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=50)
