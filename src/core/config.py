"""
Configuration settings for the Multimodal RAG Chat System.
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # API Keys
    OPENAI_API_KEY: Optional[str] = Field(default=None)
    GROQ_API_KEY: Optional[str] = Field(default=None)
    HUGGINGFACE_API_KEY: Optional[str] = Field(default=None)
    
    # Model Configuration
    DEFAULT_LLM_MODEL: str = Field(default="llama-3.3-70b-versatile")
    DEFAULT_EMBEDDING_MODEL: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    DEFAULT_OCR_ENGINE: str = Field(default="tesseract")
    DEFAULT_LLM_PROVIDER: str = Field(default="groq")
    
    # OCR Configuration
    TESSERACT_PATH: Optional[str] = Field(default=r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    
    # Processing Limits
    MAX_FILE_SIZE_MB: int = Field(default=100)
    MAX_TOKENS_PER_CHUNK: int = Field(default=4000)
    MAX_IMAGES_PER_PDF: int = Field(default=1000)
    MAX_MEMORY_USAGE_GB: float = Field(default=2.0)
    
    # Vector Store Configuration
    VECTOR_STORE_TYPE: str = Field(default="chroma")  # chroma, faiss
    CHROMA_PERSIST_DIRECTORY: str = Field(default="./data/chroma_db")
    FAISS_INDEX_PATH: str = Field(default="./data/faiss_index")
    
    # Chat Configuration
    MAX_CHAT_HISTORY: int = Field(default=50)
    RESPONSE_TEMPERATURE: float = Field(default=0.3)
    MAX_RESPONSE_TOKENS: int = Field(default=1000)
    
    # UI Configuration
    STREAMLIT_THEME: str = Field(default="light")
    ENABLE_FILE_UPLOAD: bool = Field(default=True)
    ENABLE_BATCH_PROCESSING: bool = Field(default=True)
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": True,
        "env_prefix": ""
    }

# Global settings instance
settings = Settings()

# Directory structure
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
IMAGES_DIR = DATA_DIR / "images"
CACHE_DIR = DATA_DIR / "cache"
LOGS_DIR = DATA_DIR / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, UPLOADS_DIR, IMAGES_DIR, CACHE_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Supported file types
SUPPORTED_FILE_TYPES = {
    'pdf': ['.pdf'],
    'document': ['.doc', '.docx', '.txt', '.rtf'],
    'spreadsheet': ['.csv', '.xlsx', '.xls'],
    'image': ['.jpg', '.jpeg', '.png', '.tiff', '.bmp']
}

# All supported extensions
ALL_SUPPORTED_EXTENSIONS = []
for extensions in SUPPORTED_FILE_TYPES.values():
    ALL_SUPPORTED_EXTENSIONS.extend(extensions)

# LLM Model configurations
LLM_MODELS = {
    "openai": {
        "gpt-3.5-turbo": {"max_tokens": 4096, "cost_per_1k": 0.002},
        "gpt-4": {"max_tokens": 8192, "cost_per_1k": 0.03},
        "gpt-4-turbo": {"max_tokens": 128000, "cost_per_1k": 0.01}
    },
    "groq": {
        "llama2-70b-4096": {"max_tokens": 4096, "cost_per_1k": 0.0008},
        "mixtral-8x7b-32768": {"max_tokens": 32768, "cost_per_1k": 0.0006}
    },
    "huggingface": {
        "microsoft/DialoGPT-medium": {"max_tokens": 1024, "cost_per_1k": 0.0},
        "google/flan-t5-large": {"max_tokens": 512, "cost_per_1k": 0.0}
    }
}

# Embedding model configurations
EMBEDDING_MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": {"dimensions": 384, "max_seq_length": 256},
    "sentence-transformers/all-mpnet-base-v2": {"dimensions": 768, "max_seq_length": 384},
    "text-embedding-ada-002": {"dimensions": 1536, "max_seq_length": 8191}
}

# OCR Engine configurations
OCR_ENGINES = {
    "tesseract": {"languages": ["eng", "spa", "fra", "deu"], "confidence_threshold": 60},
    "easyocr": {"languages": ["en", "es", "fr", "de"], "confidence_threshold": 0.6},
    "paddleocr": {"languages": ["en", "ch"], "confidence_threshold": 0.6}
}

# LLM Settings
LLM_SETTINGS = {
    'api_base': 'http://localhost:11434',
    'default_model': 'mistral',
    'timeout': 30,
    'max_retries': 3,
    'retry_delay': 1,
    'fallback_enabled': True
}

# Model Configuration
MODEL_SETTINGS = {
    'summarization': {
        'default_model': 'gpt-3.5-turbo',
        'fallback_model': 'facebook/bart-large-cnn',
        'max_tokens': 150,
        'temperature': 0.3
    },
    'image_analysis': {
        'default_model': 'Salesforce/blip-image-captioning-large',  # Changed from LLaVA
        'fallback_model': 'Salesforce/blip-image-captioning-base'   # Changed fallback
    },
    'ocr': {
        'default_engine': 'tesseract',
        'fallback_engines': ['easyocr', 'paddleocr']
    }
}

# API Configuration
API_SETTINGS = {
    'openai': {
        'api_key': None,  # Set via environment variable
        'organization': None  # Optional
    },
    'azure': {
        'api_key': None,
        'endpoint': None
    }
}

def get_api_key(service: str) -> Optional[str]:
    """Get API key for a specific service."""
    api_keys = {
        "openai": settings.OPENAI_API_KEY,
        "groq": settings.GROQ_API_KEY,
        "huggingface": settings.HUGGINGFACE_API_KEY
    }
    return api_keys.get(service.lower())

def validate_api_keys() -> Dict[str, bool]:
    """Validate which API keys are available."""
    return {
        "openai": bool(settings.OPENAI_API_KEY),
        "groq": bool(settings.GROQ_API_KEY),
        "huggingface": bool(settings.HUGGINGFACE_API_KEY)
    }

def get_available_models() -> Dict[str, list]:
    """Get available models based on configured API keys."""
    available = validate_api_keys()
    models = {}
    
    for provider, is_available in available.items():
        if is_available and provider in LLM_MODELS:
            models[provider] = list(LLM_MODELS[provider].keys())
    
    return models

# Memory and performance settings
MEMORY_SETTINGS = {
    "max_memory_usage": int(settings.MAX_MEMORY_USAGE_GB * 1024 * 1024 * 1024),  # Convert to bytes
    "cleanup_interval": 100,  # Operations between cleanup
    "batch_size": 50,  # Items per batch
    "max_concurrent_processes": 4
}

# Logging configuration
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        },
    },
    "handlers": {
        "default": {
            "level": "INFO",
            "formatter": "standard",
            "class": "logging.StreamHandler",
        },
        "file": {
            "level": "DEBUG",
            "formatter": "standard",
            "class": "logging.FileHandler",
            "filename": str(LOGS_DIR / "app.log"),
            "mode": "a",
        },
    },
    "loggers": {
        "": {
            "handlers": ["default", "file"],
            "level": "INFO",
            "propagate": False
        }
    }
}
