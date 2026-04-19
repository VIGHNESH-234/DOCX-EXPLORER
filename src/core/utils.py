"""
Utility functions for the Multimodal RAG Chat System.
"""

import os
import logging
import hashlib
import json
import time
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import pandas as pd
from datetime import datetime

try:
    # Try relative import first (when imported as module)
    from .config import settings, DATA_DIR, LOGS_DIR
except ImportError:
    # Fall back to absolute import (when run directly)
    from config import settings, DATA_DIR, LOGS_DIR

# Configure logging
logger = logging.getLogger(__name__)

def setup_logging():
    """Set up comprehensive logging for the application."""
    log_file = LOGS_DIR / f"app_{datetime.now().strftime('%Y%m%d')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

def validate_file_size(file_size: int, max_size_mb: Optional[int] = None) -> bool:
    """Validate file size against limits."""
    max_size = (max_size_mb or settings.MAX_FILE_SIZE_MB) * 1024 * 1024
    return file_size <= max_size

def get_file_hash(file_path: Union[str, Path]) -> str:
    """Generate MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def get_content_hash(content: str) -> str:
    """Generate MD5 hash of text content."""
    return hashlib.md5(content.encode('utf-8')).hexdigest()

def format_file_size(size_bytes: float) -> str:
    """Format file size in human readable format."""
    if size_bytes == 0:
        return "0 B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024
        i += 1
    
    return f"{size_bytes:.1f} {size_names[i]}"

def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    if not text:
        return ""
    
    # Remove excessive whitespace
    text = ' '.join(text.split())
    
    # Remove control characters
    text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\t')
    
    return text.strip()

def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """Truncate text to maximum length."""
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix

def extract_metadata_from_path(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Extract metadata from file path."""
    path = Path(file_path)
    
    metadata = {
        'filename': path.name,
        'extension': path.suffix.lower(),
        'stem': path.stem,
        'parent_dir': path.parent.name,
        'file_size': path.stat().st_size if path.exists() else 0,
        'modified_time': path.stat().st_mtime if path.exists() else 0,
        'created_time': path.stat().st_ctime if path.exists() else 0
    }
    
    return metadata

def save_processing_stats(stats: Dict[str, Any], filename: str = "processing_stats.json"):
    """Save processing statistics to file."""
    stats_file = DATA_DIR / filename
    
    # Load existing stats
    existing_stats = []
    if stats_file.exists():
        try:
            with open(stats_file, 'r') as f:
                existing_stats = json.load(f)
        except Exception as e:
            logger.warning(f"Could not load existing stats: {e}")
    
    # Add timestamp
    stats['timestamp'] = time.time()
    stats['datetime'] = datetime.now().isoformat()
    
    # Append new stats
    existing_stats.append(stats)
    
    # Keep only last 100 entries
    existing_stats = existing_stats[-100:]
    
    # Save updated stats
    try:
        with open(stats_file, 'w') as f:
            json.dump(existing_stats, f, indent=2)
    except Exception as e:
        logger.error(f"Could not save processing stats: {e}")

def load_processing_stats(filename: str = "processing_stats.json") -> List[Dict[str, Any]]:
    """Load processing statistics from file."""
    stats_file = DATA_DIR / filename
    
    if not stats_file.exists():
        return []
    
    try:
        with open(stats_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Could not load processing stats: {e}")
        return []

def create_backup(source_path: Union[str, Path], backup_dir: Optional[Path] = None):
    """Create backup of important files."""
    source_path = Path(source_path)
    backup_dir = backup_dir or (DATA_DIR / "backups")
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    if source_path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{source_path.stem}_{timestamp}{source_path.suffix}"
        backup_path = backup_dir / backup_name
        
        try:
            import shutil
            shutil.copy2(source_path, backup_path)
            logger.info(f"Created backup: {backup_path}")
            return backup_path
        except Exception as e:
            logger.error(f"Could not create backup: {e}")
            return None

def cleanup_temp_files(temp_dir: Optional[Path] = None, max_age_hours: int = 24):
    """Clean up temporary files older than specified age."""
    temp_dir = temp_dir or Path.cwd() / "temp"
    
    if not temp_dir.exists():
        return
    
    current_time = time.time()
    max_age_seconds = max_age_hours * 3600
    
    cleaned_count = 0
    for file_path in temp_dir.rglob("*"):
        if file_path.is_file():
            try:
                file_age = current_time - file_path.stat().st_mtime
                if file_age > max_age_seconds:
                    file_path.unlink()
                    cleaned_count += 1
            except Exception as e:
                logger.warning(f"Could not clean temp file {file_path}: {e}")
    
    if cleaned_count > 0:
        logger.info(f"Cleaned up {cleaned_count} temporary files")

def validate_environment():
    """Validate environment setup and dependencies."""
    issues = []
    
    # Check required directories
    required_dirs = [DATA_DIR, LOGS_DIR]
    for dir_path in required_dirs:
        if not dir_path.exists():
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                issues.append(f"Cannot create directory {dir_path}: {e}")
    
    # Check API keys
    try:
        from src.core.config import validate_api_keys
    except ImportError:
        from src.core.config import validate_api_keys
    api_status = validate_api_keys()
    if not any(api_status.values()):
        issues.append("No API keys configured - some features may not work")
    
    # Check disk space
    try:
        import shutil
        total, used, free = shutil.disk_usage(DATA_DIR)
        free_gb = free / (1024**3)
        if free_gb < 1:  # Less than 1GB free
            issues.append(f"Low disk space: {free_gb:.1f}GB free")
    except Exception as e:
        issues.append(f"Cannot check disk space: {e}")
    
    return issues

def format_processing_time(seconds: float) -> str:
    """Format processing time in human readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"

def get_system_info() -> Dict[str, Any]:
    """Get system information for debugging."""
    import platform
    import psutil
    
    try:
        info = {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'cpu_count': psutil.cpu_count(),
            'memory_total': psutil.virtual_memory().total,
            'memory_available': psutil.virtual_memory().available,
            'disk_usage': psutil.disk_usage('/').percent if os.name != 'nt' else psutil.disk_usage('C:').percent
        }
        
        # Add GPU info if available
        try:
            import torch
            if torch.cuda.is_available():
                info['gpu_available'] = True
                info['gpu_count'] = torch.cuda.device_count()
                info['gpu_memory'] = torch.cuda.get_device_properties(0).total_memory
            else:
                info['gpu_available'] = False
        except ImportError:
            info['gpu_available'] = False
        
        return info
    except Exception as e:
        logger.error(f"Could not get system info: {e}")
        return {'error': str(e)}

def create_sample_documents():
    """Create sample documents for testing."""
    samples_dir = DATA_DIR / "samples"
    samples_dir.mkdir(exist_ok=True)
    
    # Sample text document
    sample_txt = samples_dir / "sample.txt"
    if not sample_txt.exists():
        with open(sample_txt, 'w') as f:
            f.write("""
# Sample Document

This is a sample text document for testing the Multimodal RAG Chat System.

## Features
- Document processing
- OCR capabilities
- Vector search
- Chat interface

## Usage
Upload this document and ask questions about its content.
            """.strip())
    
    # Sample CSV
    sample_csv = samples_dir / "sample.csv"
    if not sample_csv.exists():
        df = pd.DataFrame({
            'Name': ['Alice', 'Bob', 'Charlie'],
            'Age': [25, 30, 35],
            'City': ['New York', 'London', 'Tokyo']
        })
        df.to_csv(sample_csv, index=False)
    
    logger.info(f"Sample documents created in {samples_dir}")
    return samples_dir

class ProgressTracker:
    """Simple progress tracking utility."""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = time.time()
    
    def update(self, increment: int = 1):
        """Update progress."""
        self.current += increment
        self.current = min(self.current, self.total)
    
    def get_progress(self) -> float:
        """Get progress as percentage."""
        return (self.current / self.total) * 100 if self.total > 0 else 0
    
    def get_eta(self) -> Optional[float]:
        """Get estimated time remaining."""
        if self.current == 0:
            return None
        
        elapsed = time.time() - self.start_time
        rate = self.current / elapsed
        remaining = self.total - self.current
        
        return remaining / rate if rate > 0 else None
    
    def __str__(self) -> str:
        """String representation of progress."""
        progress = self.get_progress()
        eta = self.get_eta()
        eta_str = f", ETA: {format_processing_time(eta)}" if eta else ""
        
        return f"{self.description}: {self.current}/{self.total} ({progress:.1f}%{eta_str})"

if __name__ == "__main__":
    # Test utilities
    print("Utilities module loaded successfully")
    
    # Validate environment
    issues = validate_environment()
    if issues:
        print("Environment issues found:")
        for issue in issues:
            print(f"- {issue}")
    else:
        print("Environment validation passed")
    
    # Show system info
    print("\nSystem Information:")
    info = get_system_info()
    for key, value in info.items():
        print(f"- {key}: {value}")
