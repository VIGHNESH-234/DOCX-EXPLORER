# src/processors/data_extractor/pdf_content_extractor.py

from __future__ import annotations

import os
import io
import gc
import time
import logging
import psutil
import fitz  # PyMuPDF
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from PIL import Image

# Optional table backend
try:
    import pdfplumber  # type: ignore
    _HAS_PDFPLUMBER = True
except Exception:
    _HAS_PDFPLUMBER = False

# Project imports (adjusted to your structure)
from src.processors.data_extractor.context_reduction import get_token_count
from src.processors.data_extractor.ocr_processor import create_ocr_processor
from src.processors.data_extractor.rag_env import IMAGES_DIR
from src.processors.data_extractor.utils_logging import utils_logger as logger  # you used this name elsewhere

# ---------------------------
# TUNABLES / LIMITS
# ---------------------------
MAX_MEMORY_USAGE = 2 * 1024 * 1024 * 1024  # 2 GB
MAX_IMAGE_SIZE = 50 * 1024 * 1024          # 50 MB
MAX_IMAGES_PER_PAGE = 100                  # safety
MAX_PDF_SIZE = 100 * 1024 * 1024           # 100 MB
OCR_DPI = 300

# ---------------------------
# UTILITIES
# ---------------------------
def _validate_pdf_file(input_file: Union[str, Path, bytes], filename: Optional[str]) -> tuple[Optional[fitz.Document], str]:
    """
    Returns (fitz.Document, doc_name). For bytes input, filename must be provided.
    """
    try:
        if isinstance(input_file, bytes):
            if not filename:
                filename = "uploaded_document.pdf"
            doc = fitz.open(stream=input_file, filetype="pdf")
            return doc, filename
        else:
            p = Path(input_file)
            if not p.exists():
                logger.error(f"File not found: {p}")
                return None, ""
            if p.suffix.lower() != ".pdf":
                logger.error(f"Not a PDF: {p}")
                return None, ""
            if p.stat().st_size > MAX_PDF_SIZE:
                logger.error(f"PDF too large: {p.stat().st_size/1024/1024:.1f} MB")
                return None, ""
            doc = fitz.open(str(p))
            return doc, p.name
    except Exception as e:
        logger.error(f"Failed to open PDF: {e}")
        return None, ""

def _ensure_dir(path: Union[str, Path]):
    Path(path).mkdir(parents=True, exist_ok=True)

def _recoverpix(doc: fitz.Document, img_item: tuple) -> Dict[str, Any]:
    """
    Robust image extraction similar to your previous approach.
    """
    xref = img_item[0]
    smask = img_item[1]

    if smask > 0:
        pix0 = fitz.Pixmap(doc.extract_image(xref)["image"])
        if pix0.alpha:
            pix0 = fitz.Pixmap(pix0, 0)
        mask = fitz.Pixmap(doc.extract_image(smask)["image"])
        try:
            pix = fitz.Pixmap(pix0, mask)
        except Exception:
            pix = fitz.Pixmap(doc.extract_image(xref)["image"])
        ext = "pam" if pix0.n > 3 else "png"
        return {"ext": ext, "colorspace": pix.colorspace.n, "image": pix.tobytes(ext)}

    if "/ColorSpace" in doc.xref_object(xref, compressed=True):
        pix = fitz.Pixmap(doc, xref)
        pix = fitz.Pixmap(fitz.csRGB, pix)
        return {"ext": "png", "colorspace": 3, "image": pix.tobytes("png")}
    return doc.extract_image(xref)

def _extract_images_for_page(
    doc: fitz.Document,
    page_index: int,
    imgdir: Optional[str],
    source_name: str,
    store_to_disk: bool
) -> List[Dict[str, Any]]:
    """
    Return a list of rows for the vector store where each row describes an image.
    We store a short textual caption in 'content' (so it can be embedded/searched),
    and detailed attributes in 'metadata'. If store_to_disk=True, we save the image bytes.
    """
    rows: List[Dict[str, Any]] = []
    try:
        img_list = doc.get_page_images(page_index)
        if not img_list:
            return rows

        if len(img_list) > MAX_IMAGES_PER_PAGE:
            logger.warning(f"Page {page_index+1}: too many images ({len(img_list)}); truncating.")
            img_list = img_list[:MAX_IMAGES_PER_PAGE]

        page_no = page_index + 1
        subdir = None
        if imgdir:
            subdir = os.path.join(imgdir, Path(source_name).stem, f"page_{page_no:04d}")
            if store_to_disk:
                _ensure_dir(subdir)

        for i, img in enumerate(img_list):
            try:
                xref, _, width, height = img[0], img[1], img[2], img[3]
                if width <= 0 or height <= 0:
                    continue

                image = _recoverpix(doc, img)
                if not image or "image" not in image:
                    continue
                b = image["image"]
                if len(b) > MAX_IMAGE_SIZE:
                    logger.warning(f"Skipping large image ({len(b)/1024/1024:.1f} MB)")
                    continue

                ext = image.get("ext", "png")
                image_id = f"p{page_no:04d}_img{i+1:03d}.{ext}"
                file_path = None
                if store_to_disk and subdir:
                    file_path = os.path.join(subdir, image_id)
                    with open(file_path, "wb") as f:
                        f.write(b)

                caption = f"Image extracted from {source_name}, page {page_no}, size {width}x{height}."
                row = {
                    "source": source_name,
                    "page": page_no,
                    "content_type": "image",
                    "content": caption,
                    "token_count": get_token_count(caption),
                    "metadata": {
                        "image_id": image_id,
                        "width": int(width),
                        "height": int(height),
                        "colorspace": int(image.get("colorspace", 0)),
                        "size_bytes": len(b),
                        **({"file_path": file_path} if file_path else {})
                    },
                }
                rows.append(row)
            except Exception as e:
                logger.warning(f"Image extraction error on page {page_no}: {e}")
                continue

        return rows
    except Exception as e:
        logger.warning(f"Error extracting images for page {page_index+1}: {e}")
        return rows

def _extract_text_for_page(
    page: fitz.Page,
    use_ocr: bool,
    ocr_engine: str
) -> str:
    """
    Extract text from a page; if empty and OCR requested, OCR the rendered bitmap.
    """
    text = page.get_text().strip()
    if text:
        return text

    if not use_ocr:
        return ""

    try:
        ocr = create_ocr_processor(ocr_engine)
    except Exception as e:
        logger.warning(f"OCR not available: {e}")
        return ""

    try:
        pix = page.get_pixmap(dpi=OCR_DPI)
        img_bytes = pix.tobytes("png")
        # Convert bytes to PIL Image for OCR processing
        img = Image.open(io.BytesIO(img_bytes))
        out = ocr.extract_text_from_image(img)

        # out is expected to be a dict like {'text': '...', 'confidence': ..., ...}
        if isinstance(out, dict):
            return (out.get("text") or "").strip()
        elif isinstance(out, str):
            return out.strip()
        else:
            return ""
    except Exception as e:
        logger.warning(f"OCR failed on page {page.number+1}: {e}")
        return ""


def _rows_from_text(source_name: str, page_no: int, text: str) -> List[Dict[str, Any]]:
    if not text:
        return []
    content = text
    return [{
        "source": source_name,
        "page": page_no,
        "content_type": "text",
        "content": content,
        "token_count": get_token_count(content),
        "metadata": {}
    }]

def _rows_from_tables_pdfplumber(
    source_name: str,
    page_no: int,
    page_obj: "pdfplumber.page.Page"  # type: ignore
) -> List[Dict[str, Any]]:
    """
    Use pdfplumber to extract tables, returning both raw CSV (table_data) and a short summary (table_summary).
    """
    rows: List[Dict[str, Any]] = []
    try:
        # Try multiple table settings for better recall
        candidate_settings = [
            {"vertical_strategy": "lines", "horizontal_strategy": "lines"},
            {"vertical_strategy": "text", "horizontal_strategy": "text"},
            {"vertical_strategy": "lines", "horizontal_strategy": "text"},
            {"vertical_strategy": "text", "horizontal_strategy": "lines"},
        ]

        seen_any = False
        for ts in candidate_settings:
            try:
                tables = page_obj.extract_tables(table_settings=ts)
            except Exception:
                continue
            if not tables:
                continue

            for t_idx, table in enumerate(tables):
                # Normalize rows (strip, drop empty-only rows)
                clean_rows = []
                for r in table:
                    if r is None:
                        continue
                    cleaned = [(c or "").strip() for c in r]
                    if any(c for c in cleaned):
                        clean_rows.append(cleaned)

                if not clean_rows:
                    continue

                # Make header if first row seems header-like, else generic columns
                header = None
                first = clean_rows[0]
                header_is_texty = sum([1 for c in first if c and not any(ch.isdigit() for ch in c)]) >= max(1, len(first)//2)
                if header_is_texty:
                    header = [h if h else f"Col{i+1}" for i, h in enumerate(first)]
                    data_rows = clean_rows[1:]
                else:
                    header = [f"Col{i+1}" for i in range(len(first))]
                    data_rows = clean_rows

                df = pd.DataFrame(data_rows, columns=header)
                # Try numeric cast
                for col in df.columns:
                    try:
                        df[col] = pd.to_numeric(df[col].str.replace(",", "", regex=False))
                    except (ValueError, AttributeError, TypeError):
                        pass  # Keep original values if conversion fails

                # Serialize to TSV for dense, embedding-friendly text
                csv_text = df.to_csv(index=False, sep="\t")

                # table_data row
                content_text = f"Table extracted from {source_name}, page {page_no}:\n{csv_text}"
                rows.append({
                    "source": source_name,
                    "page": page_no,
                    "content_type": "table_data",
                    "content": content_text,
                    "token_count": get_token_count(content_text),
                    "metadata": {
                        "n_rows": int(df.shape[0]),
                        "n_cols": int(df.shape[1]),
                        "columns": df.columns.tolist(),
                        "backend": "pdfplumber",
                        "table_index": t_idx + 1
                    }
                })

                # table_summary row (short)
                summary_parts = [f"{col}: {pd.to_numeric(df[col], errors='coerce').dropna().sum():,.2f}"
                                 for col in df.columns]
                summary_text = f"Summary of table on page {page_no}: " + "; ".join(summary_parts)
                rows.append({
                    "source": source_name,
                    "page": page_no,
                    "content_type": "table_summary",
                    "content": summary_text,
                    "token_count": get_token_count(summary_text),
                    "metadata": {
                        "backend": "pdfplumber",
                        "table_index": t_idx + 1
                    }
                })
                seen_any = True

            # If we found any with this setting, don’t keep trying further settings to avoid duplicates
            if seen_any:
                break

    except Exception as e:
        logger.warning(f"pdfplumber failed on page {page_no}: {e}")

    return rows

# ---------------------------
# PUBLIC API
# ---------------------------
def create_dataframe_from_pdf(
    input_file: Union[str, Path, bytes],
    filename: Optional[str] = None,
    *,
    extract_images: bool = True,
    use_ocr: bool = True,
    ocr_engine: str = "tesseract",
    store_images_to_disk: bool = False,
    images_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Extract text, images, and tables from a PDF and return a DataFrame with rows:
    [source, page, content_type, content, token_count, metadata]
    """
    docs: List[Dict[str, Any]] = []

    # Open PDF
    doc, doc_name = _validate_pdf_file(input_file, filename)
    if doc is None:
        return pd.DataFrame(columns=["source","page","content_type","content","token_count","metadata"])

    if images_dir is None:
        images_dir = IMAGES_DIR

    try:
        # Prepare optional table doc
        plumber_doc = None
        if _HAS_PDFPLUMBER and not isinstance(input_file, bytes):
            try:
                plumber_doc = pdfplumber.open(str(Path(input_file)))
            except Exception as e:
                logger.warning(f"Failed to open pdfplumber on file: {e}")
                plumber_doc = None
        elif _HAS_PDFPLUMBER and isinstance(input_file, bytes):
            try:
                plumber_doc = pdfplumber.open(io.BytesIO(input_file))
            except Exception as e:
                logger.warning(f"Failed to open pdfplumber (bytes): {e}")
                plumber_doc = None

        for page in doc:
            # Memory guard
            if psutil.Process().memory_info().rss > MAX_MEMORY_USAGE:
                logger.error("Memory limit exceeded during PDF processing")
                break

            page_no = page.number + 1

            # TEXT
            page_text = _extract_text_for_page(page, use_ocr, ocr_engine)
            docs.extend(_rows_from_text(doc_name, page_no, page_text))

            # IMAGES
            if extract_images:
                img_rows = _extract_images_for_page(doc, page.number, images_dir, doc_name, store_to_disk=store_images_to_disk)
                docs.extend(img_rows)

            # TABLES (if backend available)
            if plumber_doc is not None:
                try:
                    ppage = plumber_doc.pages[page.number]
                    table_rows = _rows_from_tables_pdfplumber(doc_name, page_no, ppage)
                    docs.extend(table_rows)
                except Exception as e:
                    logger.warning(f"Table extraction failed on page {page_no}: {e}")

        # Build DataFrame
        df = pd.DataFrame(docs, columns=["source","page","content_type","content","token_count","metadata"])
        if df.empty:
            logger.warning(f"No content extracted from {doc_name}")
        return df

    except Exception as e:
        logger.error(f"Unexpected PDF processing error: {e}")
        return pd.DataFrame(columns=["source","page","content_type","content","token_count","metadata"])
    finally:
        try:
            doc.close()
        except Exception:
            pass
        try:
            if plumber_doc is not None:
                plumber_doc.close()
        except Exception:
            pass
        gc.collect()


def process_uploaded_pdf(
    file_bytes: bytes,
    filename: str,
    *,
    extract_images: bool = True,
    use_ocr: bool = True,
    ocr_engine: str = "tesseract",
    store_images_to_disk: bool = False,
    images_dir: Optional[str] = None
) -> pd.DataFrame:
    """
    Convenience wrapper for Streamlit uploads (bytes + filename).
    """
    return create_dataframe_from_pdf(
        input_file=file_bytes,
        filename=filename,
        extract_images=extract_images,
        use_ocr=use_ocr,
        ocr_engine=ocr_engine,
        store_images_to_disk=store_images_to_disk,
        images_dir=images_dir
    )


def process_multiple_uploaded_pdfs(
    files: List[tuple[bytes, str]],
    **kwargs
) -> pd.DataFrame:
    """
    Accepts a list of (file_bytes, filename) tuples and concatenates results.
    """
    all_dfs = []
    for fb, fn in files:
        df = process_uploaded_pdf(fb, fn, **kwargs)
        if not df.empty:
            all_dfs.append(df)
    if not all_dfs:
        return pd.DataFrame(columns=["source","page","content_type","content","token_count","metadata"])
    return pd.concat(all_dfs, ignore_index=True)
