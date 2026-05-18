import uuid
import logging
import os
import fitz  # PyMuPDF
import easyocr
import numpy as np
from PIL import Image

from procedures.app_config import config

logger = logging.getLogger(__name__)

# Initialize EasyOCR Reader once (global for performance)
_reader = None

def get_easyocr_reader():
    global _reader
    if _reader is None:
        logger.info(f"Initializing EasyOCR with languages: {config.OCR_LANGUAGES}")
        _reader = easyocr.Reader(config.OCR_LANGUAGES, gpu=False)
    return _reader


def extract_table_with_easyocr(page_image: Image.Image) -> list:
    """
    Uses EasyOCR to detect text and performs spatial clustering.
    Last-resort fallback for scanned / image-only pages.
    """
    logger.info("Running EasyOCR spatial clustering for table extraction...")
    reader = get_easyocr_reader()

    img_np = np.array(page_image)
    results = reader.readtext(img_np)

    words = []
    for (bbox, text, prob) in results:
        text = text.strip()
        if text:
            words.append({
                'text': text,
                'left': bbox[0][0],
                'top': bbox[0][1],
                'right': bbox[1][0],
                'bottom': bbox[2][1],
                'height': bbox[2][1] - bbox[0][1]
            })

    if not words:
        return []

    words.sort(key=lambda w: w['top'])
    rows = []

    current_row = [words[0]]
    current_top = words[0]['top']
    current_bottom = words[0]['bottom']

    for word in words[1:]:
        word_mid_y = word['top'] + (word['bottom'] - word['top']) / 2
        if current_top <= word_mid_y <= current_bottom:
            current_row.append(word)
            current_bottom = max(current_bottom, word['bottom'])
            current_top = min(current_top, word['top'])
        else:
            rows.append(current_row)
            current_row = [word]
            current_top = word['top']
            current_bottom = word['bottom']

    if current_row:
        rows.append(current_row)

    extracted_data = []
    for row in rows:
        row.sort(key=lambda w: w['left'])
        if not row:
            continue

        cells = []
        current_cell = row[0].copy()

        for word in row[1:]:
            dist = word['left'] - current_cell['right']
            if dist < word['height'] * 1.8:
                current_cell['text'] += " " + word['text']
                current_cell['right'] = word['right']
            else:
                cells.append(current_cell['text'])
                current_cell = word.copy()
        cells.append(current_cell['text'])

        if cells:
            extracted_data.append({f"col_{i}": t for i, t in enumerate(cells)})

    return extracted_data


# ── Merged-Cell Custom Fallback Parser ──────────────────────────────────────

def _cluster_coords(coords: list, tolerance: float = 4.0) -> list:
    """
    Cluster near-identical coordinate values into canonical grid boundary lines.
    Returns sorted list of representative (averaged) values.
    """
    if not coords:
        return []
    coords = sorted(set(coords))
    clusters: list = [[coords[0]]]
    for v in coords[1:]:
        if v - clusters[-1][-1] <= tolerance:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / len(c) for c in clusters]


def extract_table_merged_cells(page: fitz.Page) -> list:
    """
    Custom merged-cell table parser using PyMuPDF vector drawing analysis.

    How it works
    ────────────
    1. Collect every horizontal and vertical line segment / rectangle border
       drawn on the page (PDF table grids are almost always vector paths).
    2. Cluster the x/y coordinates into canonical column and row boundaries.
    3. For each [row, col] slot, clip PyMuPDF's text extraction to that cell's
       bounding box.
    4. Detect merged cells by checking whether the shared boundary between two
       adjacent slots has an actual line in the drawing layer:
         • No vertical divider between col c and c+1  →  colspan (merge right)
         • No horizontal divider between row r and r+1 →  rowspan (carry down)
    5. Apply merges in-place: combined text for colspans, propagated text for
       rowspans.
    6. Return rows as list-of-dicts. Returns [] if the grid is too sparse (lets
       EasyOCR take over).

    Parameters
    ──────────
    page : fitz.Page  — already-opened PyMuPDF page object

    Returns
    ───────
    list[dict]  — data rows (header used as keys), or [] on failure/skip.
    """
    logger.info("Running merged-cell custom parser (vector line analysis)...")

    # ── 1. Harvest all line segments and rect borders ────────────────────────
    h_ys: list = []   # canonical y-values for horizontal lines
    v_xs: list = []   # canonical x-values for vertical lines
    h_lines: list = []  # (x0, y, x1, y)
    v_lines: list = []  # (x, y0, x, y1)

    H_TOL = 1.5  # px — max deviation from perfectly horizontal/vertical

    for d in page.get_drawings():
        for item in d.get("items", []):
            kind = item[0]

            if kind == "l":  # straight line
                p1, p2 = item[1], item[2]
                dx = abs(p2.x - p1.x)
                dy = abs(p2.y - p1.y)

                if dy <= H_TOL and dx > 5:           # horizontal
                    y_mid = (p1.y + p2.y) / 2
                    h_ys.append(y_mid)
                    h_lines.append((min(p1.x, p2.x), y_mid, max(p1.x, p2.x), y_mid))

                elif dx <= H_TOL and dy > 5:         # vertical
                    x_mid = (p1.x + p2.x) / 2
                    v_xs.append(x_mid)
                    v_lines.append((x_mid, min(p1.y, p2.y), x_mid, max(p1.y, p2.y)))

            elif kind == "re":  # rectangle → 4 border lines
                r: fitz.Rect = item[1]
                if r.width < 5 or r.height < 5:
                    continue
                h_ys.extend([r.y0, r.y1])
                v_xs.extend([r.x0, r.x1])
                h_lines.extend([
                    (r.x0, r.y0, r.x1, r.y0),
                    (r.x0, r.y1, r.x1, r.y1),
                ])
                v_lines.extend([
                    (r.x0, r.y0, r.x0, r.y1),
                    (r.x1, r.y0, r.x1, r.y1),
                ])

    if not h_ys or not v_xs:
        logger.debug("No vector drawing lines found; merged-cell parser skipping.")
        return []

    # ── 2. Cluster into canonical grid coordinates ───────────────────────────
    row_ys = _cluster_coords(h_ys, tolerance=4.0)   # y-boundaries (rows)
    col_xs = _cluster_coords(v_xs, tolerance=4.0)   # x-boundaries (cols)

    num_rows = len(row_ys) - 1
    num_cols = len(col_xs) - 1

    if num_rows < 1 or num_cols < 1:
        logger.debug("Grid dimensions < 1 after clustering; merged-cell parser skipping.")
        return []

    logger.debug(f"Grid detected: {num_rows} rows × {num_cols} cols")

    # ── 3. Extract text per cell slot ────────────────────────────────────────
    # grid[r][c] = raw text string (may be "")
    grid: list = [[None] * num_cols for _ in range(num_rows)]

    for r in range(num_rows):
        for c in range(num_cols):
            x0, y0 = col_xs[c], row_ys[r]
            x1, y1 = col_xs[c + 1], row_ys[r + 1]
            inset = 1.5   # px inset from border to avoid grabbing border strokes
            clip = fitz.Rect(x0 + inset, y0 + inset, x1 - inset, y1 - inset)
            if clip.is_empty or clip.is_infinite:
                grid[r][c] = ""
                continue
            grid[r][c] = page.get_text("text", clip=clip).strip()

    # ── 4. Helper: does a dividing line exist at a shared boundary? ──────────

    def _vline_present(x_val: float, y_top: float, y_bot: float) -> bool:
        """Return True if any vertical segment passes through (x_val, mid_y)."""
        mid_y = (y_top + y_bot) / 2
        for (vx, vy0, _, vy1) in v_lines:
            if abs(vx - x_val) <= 4.0 and vy0 - 2 <= mid_y <= vy1 + 2:
                return True
        return False

    def _hline_present(y_val: float, x_left: float, x_right: float) -> bool:
        """Return True if any horizontal segment passes through (mid_x, y_val)."""
        mid_x = (x_left + x_right) / 2
        for (hx0, hy, hx1, _) in h_lines:
            if abs(hy - y_val) <= 4.0 and hx0 - 2 <= mid_x <= hx1 + 2:
                return True
        return False

    # ── 5. Resolve colspan and rowspan ───────────────────────────────────────
    resolved: list = [[str(grid[r][c] or "") for c in range(num_cols)] for r in range(num_rows)]

    # Colspan: when no vertical divider exists between col c and c+1,
    # concatenate text into col c and blank col c+1.
    for r in range(num_rows):
        y_top, y_bot = row_ys[r], row_ys[r + 1]
        c = 0
        while c < num_cols - 1:
            divider_x = col_xs[c + 1]
            if not _vline_present(divider_x, y_top, y_bot):
                combined = (resolved[r][c] + " " + resolved[r][c + 1]).strip()
                resolved[r][c] = combined
                resolved[r][c + 1] = "\x00"  # sentinel — consumed by colspan
            c += 1

    # Remove colspan sentinels so the row still has the right column count
    # (keep them as empty strings; header alignment is maintained by index)
    for r in range(num_rows):
        resolved[r] = ["" if v == "\x00" else v for v in resolved[r]]

    # Rowspan: when no horizontal divider exists between row r and r+1,
    # carry the content of row r downward into row r+1 (if r+1 slot is empty).
    for r in range(num_rows - 1):
        for c in range(num_cols):
            divider_y = row_ys[r + 1]
            x_left, x_right = col_xs[c], col_xs[c + 1]
            if not _hline_present(divider_y, x_left, x_right):
                if resolved[r][c] and not resolved[r + 1][c]:
                    resolved[r + 1][c] = resolved[r][c]   # propagate down

    # ── 6. Strip fully-empty rows ────────────────────────────────────────────
    non_empty = [row for row in resolved if any(cell.strip() for cell in row)]

    if len(non_empty) < 2:
        logger.debug("Merged-cell parser: result has <2 rows; yielding to next fallback.")
        return []

    # ── 7. Build list-of-dicts with header row ───────────────────────────────
    header = [h.strip() if h.strip() else f"col_{i}" for i, h in enumerate(non_empty[0])]
    formatted: list = []
    for row in non_empty[1:]:
        row_dict = {
            header[i]: (row[i].strip() if i < len(row) else "")
            for i in range(len(header))
        }
        formatted.append(row_dict)

    logger.info(
        f"Merged-cell parser: recovered {len(formatted)} data rows × "
        f"{len(header)} cols (span-aware via vector line analysis)."
    )
    return formatted


# ── Azure DI Table Integration ───────────────────────────────────────────────

def run_table_azure(pdf_path: str, page_no: int) -> list:
    """
    Use Azure Document Intelligence (prebuilt-layout) for table extraction.
    Natively handles merged cells and complex formatting.
    """
    try:
        from azure.core.credentials import AzureKeyCredential
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.ai.documentintelligence.models import AnalyzeDocumentRequest

        client = DocumentIntelligenceClient(
            endpoint=config.AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT,
            credential=AzureKeyCredential(config.AZURE_DOCUMENT_INTELLIGENCE_KEY)
        )

        with open(pdf_path, "rb") as f:
            poller = client.begin_analyze_document(
                "prebuilt-layout",
                AnalyzeDocumentRequest(bytes_source=f.read()),
                pages=f"{page_no}"
            )

        result = poller.result()
        extracted_tables = []

        if not result.tables:
            return []

        for tab in result.tables:
            num_rows = tab.row_count
            num_cols = tab.column_count
            grid = [["" for _ in range(num_cols)] for _ in range(num_rows)]

            for cell in tab.cells:
                grid[cell.row_index][cell.column_index] = cell.content

            if not grid:
                continue

            header = grid[0]
            formatted_rows = [
                {
                    (header[i] if i < len(header) and header[i] else f"col_{i}"): val
                    for i, val in enumerate(r)
                }
                for r in grid[1:]
            ]

            extracted_tables.append({
                "table_id": str(uuid.uuid4()),
                "rows": formatted_rows,
                "status": "parsed",
                "method": "azure_layout",
            })

        return extracted_tables

    except Exception as e:
        logger.warning(f"Azure table extraction failed: {e}")
        return []


# ── Unified Extraction Entry Point ───────────────────────────────────────────

def process_table_extraction(input_payload: dict) -> dict:
    """
    Unified Table Extraction with a 4-step fallback chain:

      Step 1  – Azure Document Intelligence (best accuracy; native merge support)
      Step 2  – PyMuPDF find_tables()       (fast; no colspan/rowspan support)
      Step 2b – Merged-Cell Custom Parser   (vector line analysis; fills spans)
      Step 3  – EasyOCR spatial clustering  (scanned / image-only pages)

    Step 2b activates when:
      (a) PyMuPDF returned no tables, OR
      (b) PyMuPDF returned tables where >30 % of cells are None
          (a reliable indicator the layout has merged cells).
    """
    page_no = input_payload.get("page_no")
    pdf_path = input_payload.get("pdf_path")
    label = input_payload.get("label", "unknown")
    use_azure = input_payload.get("use_azure", True)

    if page_no is None or not pdf_path:
        return {"page_no": page_no or -1, "error_code": "INVALID_INPUT", "tables": []}

    if label not in ("commercial", "technical"):
        return {"page_no": page_no, "tables": []}

    try:
        tables: list = []

        # ── Step 1: Azure Document Intelligence ─────────────────────────────
        if use_azure and config.AZURE_DOCUMENT_INTELLIGENCE_KEY:
            logger.info(f"Step 1 – Azure DI on page {page_no}")
            tables = run_table_azure(pdf_path, page_no)

        # ── Step 2: PyMuPDF find_tables() ───────────────────────────────────
        if not tables:
            logger.info(f"Step 2 – PyMuPDF on page {page_no}")
            doc = fitz.open(pdf_path)
            page = doc[page_no - 1]

            for tab in page.find_tables().tables:
                raw = tab.extract()
                if not raw:
                    continue

                header = raw[0]
                data_rows = list(raw)[1:]

                # Quality check: fraction of None cells
                all_cells = [cell for row in data_rows for cell in row]
                none_ratio = (
                    sum(1 for c in all_cells if c is None) / max(len(all_cells), 1)
                )

                formatted_rows = [
                    {
                        (header[i] if i < len(header) and header[i] else f"col_{i}"): (
                            val if val is not None else ""
                        )
                        for i, val in enumerate(r)
                    }
                    for r in data_rows
                ]

                tables.append({
                    "table_id": str(uuid.uuid4()),
                    "rows": formatted_rows,
                    "status": "parsed",
                    "method": "pymupdf",
                    "_has_merge_issues": none_ratio > 0.30,
                })

            doc.close()

        # ── Step 2b: Merged-Cell Custom Parser ──────────────────────────────
        needs_merge_parse = (not tables) or any(
            t.get("_has_merge_issues") for t in tables
        )

        if needs_merge_parse:
            logger.info(f"Step 2b – Merged-cell custom parser on page {page_no}")
            doc = fitz.open(pdf_path)
            page = doc[page_no - 1]
            merged_rows = extract_table_merged_cells(page)
            doc.close()

            if merged_rows:
                # Drop the poor-quality PyMuPDF results and use the better parse
                tables = [t for t in tables if not t.get("_has_merge_issues")]
                tables.append({
                    "table_id": str(uuid.uuid4()),
                    "rows": merged_rows,
                    "status": "parsed",
                    "method": "merged_cell_custom_parser",
                })
                logger.info(
                    f"Merged-cell parser recovered {len(merged_rows)} rows on page {page_no}."
                )

        # ── Step 3: EasyOCR spatial clustering ──────────────────────────────
        if not tables:
            logger.info(f"Step 3 – EasyOCR on page {page_no}")
            doc = fitz.open(pdf_path)
            page = doc[page_no - 1]
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            doc.close()

            ocr_rows = extract_table_with_easyocr(img)
            if ocr_rows:
                tables.append({
                    "table_id": str(uuid.uuid4()),
                    "rows": ocr_rows,
                    "status": "parsed",
                    "method": "easyocr_spatial",
                })

        # Strip internal flags before returning
        for t in tables:
            t.pop("_has_merge_issues", None)

        return {"page_no": page_no, "tables": tables}

    except Exception as e:
        logger.error(f"Table extraction failed on page {page_no}: {e}")
        return {
            "page_no": page_no,
            "tables": [{
                "table_id": str(uuid.uuid4()),
                "rows": [],
                "status": "failed",
                "error_code": "EXTRACTION_ERROR",
                "message": str(e),
            }],
        }
