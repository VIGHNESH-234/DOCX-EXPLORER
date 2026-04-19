"""
Data extraction modules for the Multimodal RAG Chat System.
Handles PDF content extraction, OCR processing, and context reduction.
"""

from src.processors.data_extractor.pdf_content_extractor import create_dataframe_from_pdf, process_uploaded_pdf
from src.processors.data_extractor.ocr_processor import OCRProcessor, create_ocr_processor
from src.processors.data_extractor.context_reduction import get_token_count, chunk_text_by_tokens
from .table_extractor import extract_tables_from_pdf


__all__ = [
    'create_dataframe_from_pdf', 
    'process_uploaded_pdf',
    'OCRProcessor', 
    'create_ocr_processor',
    'get_token_count', 
    'chunk_text_by_tokens',
    'extract_tables_from_pdf'
]
