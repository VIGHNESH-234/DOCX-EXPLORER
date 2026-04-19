"""
RAG Environment Configuration
This module provides path configurations for the RAG system.
"""

import os
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
INPUT_DATA = DATA_DIR / "uploads"
MANUALS_DIR = DATA_DIR / "manuals"
CACHE_DIR = DATA_DIR / "cache"
LOGS_DIR = DATA_DIR / "logs"

# Vector store directories
CHROMA_DB_DIR = DATA_DIR / "chroma_db"
FAISS_INDEX_DIR = DATA_DIR / "faiss_index"

# Create directories if they don't exist
for directory in [DATA_DIR, IMAGES_DIR, INPUT_DATA, MANUALS_DIR, CACHE_DIR, LOGS_DIR, CHROMA_DB_DIR, FAISS_INDEX_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Convert to strings for backward compatibility
IMAGES_DIR = str(IMAGES_DIR)
INPUT_DATA = str(INPUT_DATA)
MANUALS_DIR = str(MANUALS_DIR)
CACHE_DIR = str(CACHE_DIR)
LOGS_DIR = str(LOGS_DIR)
CHROMA_DB_DIR = str(CHROMA_DB_DIR)
FAISS_INDEX_DIR = str(FAISS_INDEX_DIR)

# Cache directories for summarization
TEXT_SUMMARIES_CACHE_DIR = CACHE_DIR + "/text_summaries"
IMG_SUMMARIES_CACHE_DIR = CACHE_DIR + "/image_summaries"
OCR_CACHE_DIR = CACHE_DIR + "/ocr_results"

# Create cache directories
for cache_dir in [TEXT_SUMMARIES_CACHE_DIR, IMG_SUMMARIES_CACHE_DIR, OCR_CACHE_DIR]:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

# Export cache paths
__all__ = [
    'IMAGES_DIR', 'INPUT_DATA', 'MANUALS_DIR', 'CACHE_DIR', 'LOGS_DIR',
    'TEXT_SUMMARIES_CACHE_DIR', 'IMG_SUMMARIES_CACHE_DIR', 'OCR_CACHE_DIR'
]
