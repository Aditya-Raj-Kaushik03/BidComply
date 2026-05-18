"""
Image & Chart Handling Section.

Consolidates:
- Image Extraction (PyMuPDF)
- Chart & Table Detection (OpenCV + Keywords)
- Image Analysis (YOLOv8 + EasyOCR + Captions)
- Azure Computer Vision (as fallback/optional)
"""

import os
import fitz  # PyMuPDF
import logging
import uuid
import cv2
import numpy as np
import torch
from typing import List, Optional

from procedures.app_models.schemas import ImageMetadata, ChartDetectionResult, ImageAnalysisResult
from procedures.app_config.config import YOLO_WEIGHTS, OCR_LANGUAGES
from procedures.app_config import config as _cfg

logger = logging.getLogger(__name__)

# Resolved once at import time from the centralized config
_GPU_AVAILABLE: bool = _cfg.TORCH_DEVICE == "cuda"

# --- Lazy Loaders for Heavy Models ---
import threading
_yolo_lock = threading.Lock()
_ocr_lock = threading.Lock()
_gpu_infer_lock = threading.Lock()
_yolo_model = None
_ocr_reader = None

def _get_yolo():
    global _yolo_model
    if _yolo_model is None:
        with _yolo_lock:
            if _yolo_model is None:  # double-checked locking
                try:
                    from ultralytics import YOLO
                    _yolo_model = YOLO(YOLO_WEIGHTS)
                    logger.info(f"Loaded YOLOv8 model: {YOLO_WEIGHTS} (GPU: {_GPU_AVAILABLE})")
                except Exception as e:
                    logger.error(f"Failed to load YOLOv8: {e}")
    return _yolo_model

def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        with _ocr_lock:
            if _ocr_reader is None:  # double-checked locking
                try:
                    import easyocr
                    _ocr_reader = easyocr.Reader(OCR_LANGUAGES, gpu=_GPU_AVAILABLE)
                    logger.info(f"Initialized EasyOCR (langs={OCR_LANGUAGES}, GPU: {_GPU_AVAILABLE})")
                except Exception as e:
                    logger.error(f"Failed to load EasyOCR: {e}")
    return _ocr_reader


class ImageHandler:
    """
    Unified handler for all image-related processing.
    """
    def __init__(self, storage_path: str = "generated/images", processed_path: str = "generated/processed"):
        self.storage_path = storage_path
        self.processed_path = processed_path
        os.makedirs(self.storage_path, exist_ok=True)
        os.makedirs(self.processed_path, exist_ok=True)

    # --- Extraction Logic (formerly image_extractor.py) ---
    def extract_images(self, document_id: str, document_path: str, storage_path: Optional[str] = None) -> List[ImageMetadata]:
        """Extracts images from a PDF document using PyMuPDF."""
        extracted_images = []
        effective_storage = storage_path or self.storage_path
        try:
            doc = fitz.open(document_path)
            for page_index in range(len(doc)):
                page = doc[page_index]
                image_list = page.get_images(full=True)
                if not image_list: continue
                
                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    if len(image_bytes) < 2048: continue # Skip small icons

                    image_filename = f"image_{page_index}_{img_index}.{image_ext}"
                    save_dir = os.path.join(effective_storage, document_id, str(page_index + 1))
                    os.makedirs(save_dir, exist_ok=True)
                    save_path = os.path.join(save_dir, image_filename)
                    
                    with open(save_path, "wb") as f:
                        f.write(image_bytes)
                    
                    extracted_images.append(ImageMetadata(
                        image_id=str(uuid.uuid4()),
                        document_id=document_id,
                        page_number=page_index + 1,
                        image_path=save_path
                    ))
            doc.close()
            return extracted_images
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return []

    # --- Chart Detection Logic (formerly chart_detector.py) ---
    def detect_chart(self, image_path: str, image_id: str, ocr_text: str = "") -> ChartDetectionResult:
        """Detects if an image is a chart/graph/logo/diagram using OpenCV heuristics."""
        try:
            img = cv2.imread(image_path)
            if img is None: return ChartDetectionResult(image_id=image_id, is_chart=False)

            # 1. Base Analysis
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # 2. Textual/Keyword Check (Chart/Diagram hints)
            chart_keywords = ["chart", "graph", "plot", "diagram", "figure", "table", "data", "source", "axis"]
            ocr_lower = ocr_text.lower()
            keyword_match = any(kw in ocr_lower for kw in chart_keywords)

            # 3. Geometric / Edge Density Analysis
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (img.shape[0] * img.shape[1])
            
            # 4. Contour Analysis (Detect rectangles/boxes common in diagrams/charts)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            polys = []
            for cnt in contours:
                approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
                if len(approx) >= 4:
                    polys.append(approx)
            poly_count = len(polys)
            
            # Heuristic: Diagrams usually have many interconnected polygons/lines
            is_diagram = poly_count > 10 or (edge_density > 0.1 and poly_count > 5)
            
            # 5. Logo Detection (High contrast, centered, specific aspect ratios)
            # This is a fallback; YOLO is better, but OpenCV can flag "branding regions"
            h, w = gray.shape
            center_region = gray[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
            center_variance = np.var(center_region)
            is_logo_candidate = center_variance > 1000 and (0.5 < (w/h) < 2.0)

            is_chart = keyword_match or is_diagram or (edge_density > 0.05 and poly_count > 3)
            
            processed_path = None
            if is_chart or is_logo_candidate:
                os.makedirs(os.path.join(self.processed_path, image_id), exist_ok=True)
                processed_path = os.path.join(self.processed_path, image_id, "processed.jpg")
                cv2.imwrite(processed_path, img)

            return ChartDetectionResult(
                image_id=image_id,
                is_chart=is_chart,
                processed_image_path=processed_path
            )
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return ChartDetectionResult(image_id=image_id, is_chart=False)

    # --- Image Analysis Logic (formerly image_analyzer.py) ---
    def analyze_image(self, image_path: str, image_id: str) -> ImageAnalysisResult:
        """Fully analyzes image: Objects, Logos, OCR, Caption."""
        objects = []
        logos = []
        full_text = ""
        caption = "Image analysis result"
        conf = 0.0

        try:
            # 1. YOLOv8 Objects
            yolo = _get_yolo()
            if yolo:
                with _gpu_infer_lock:
                    if _GPU_AVAILABLE:
                        torch.cuda.empty_cache()
                    results = yolo(image_path, verbose=False)
                for r in results:
                    for box in r.boxes:
                        cls = int(box.cls[0])
                        label = yolo.names[cls]
                        objects.append(label)
                        conf = max(conf, float(box.conf[0]))

            # 2. EasyOCR (Result format is: [bbox, text, confidence])
            reader = _get_ocr()
            if reader:
                # Read explicitly as grayscale to avoid EasyOCR shape unpack errors
                gray_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if gray_img is not None:
                    with _gpu_infer_lock:
                        if _GPU_AVAILABLE:
                            torch.cuda.empty_cache()
                        ocr_results = reader.readtext(gray_img)
                    full_text = " ".join([res[1] for res in ocr_results if len(res) >= 2])


            # 3. Logo Heuristics (Placeholder or use specific YOLO classes)
            logo_classes = ['logo', 'brand', 'trademark']
            logos = [obj for obj in objects if obj in logo_classes]
            
            # Simple captioning
            str_objects = [str(o) for o in objects]
            obj_summary = ", ".join(list(set(str_objects)))
            if obj_summary:
                caption = f"Image containing: {obj_summary}. OCR Text: {full_text[:50]}..."

            return ImageAnalysisResult(
                image_id=image_id,
                detected_objects=list(set(objects)),
                detected_logos=list(set(logos)),
                caption=caption,
                text=full_text,
                confidence_score=conf
            )
        except Exception as e:
            import traceback
            logger.error(f"Image analysis failed: {e}\n{traceback.format_exc()}")
            return ImageAnalysisResult(image_id=image_id)
