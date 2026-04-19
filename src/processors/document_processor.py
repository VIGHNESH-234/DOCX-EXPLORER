"""
Comprehensive document processor for multiple file formats.
Extends the existing PDF processing to support DOC/DOCX, CSV, TXT, and images.
"""

import os
import io
import logging
import hashlib
import tempfile
from typing import List, Dict, Optional, Union, Tuple, Any
from pathlib import Path
import pandas as pd
from PIL import Image
import numpy as np

# Import existing modules
from src.processors.data_extractor.pdf_content_extractor import create_dataframe_from_pdf, process_uploaded_pdf
from src.processors.data_extractor.ocr_processor import OCRProcessor, create_ocr_processor
from src.processors.data_extractor.context_reduction import get_token_count, chunk_text_by_tokens
from src.processors.data_summarization.context_summarization import EnhancedTextSummarizer, EnhancedImageSummarizer
from src.core.config import settings, SUPPORTED_FILE_TYPES, MEMORY_SETTINGS

# Configure logging
logger = logging.getLogger(__name__)

class DocumentProcessor:
    """
    Comprehensive document processor supporting multiple file formats.
    """
    
    def __init__(self):
        """Initialize the document processor with all necessary components."""
        self.ocr_processor = create_ocr_processor(settings.DEFAULT_OCR_ENGINE)
        self.text_summarizer = EnhancedTextSummarizer()
        self.image_summarizer = EnhancedImageSummarizer()
        self.supported_extensions = {
            ext for exts in SUPPORTED_FILE_TYPES.values() for ext in exts
        }
        
    def is_supported_file(self, file_path: Union[str, Path]) -> bool:
        """Check if file type is supported."""
        extension = Path(file_path).suffix.lower()
        return extension in self.supported_extensions
    
    def get_file_type(self, file_path: Union[str, Path]) -> Optional[str]:
        """Determine the file type category."""
        extension = Path(file_path).suffix.lower()
        for file_type, extensions in SUPPORTED_FILE_TYPES.items():
            if extension in extensions:
                return file_type
        return None
    
    def process_document(self, 
                        file_path: Union[str, Path, bytes], 
                        filename: Optional[str] = None,
                        extract_images: bool = True,
                        use_ocr: bool = True,
                        chunk_text: bool = True) -> pd.DataFrame:
        """
        Process any supported document type and return structured data.
        
        Args:
            file_path: Path to file or file bytes
            filename: Original filename (for uploaded files)
            extract_images: Whether to extract and process images
            use_ocr: Whether to use OCR for scanned content
            chunk_text: Whether to chunk large text content
            
        Returns:
            DataFrame with processed content
        """
        try:
            # Handle bytes input (uploaded files)
            if isinstance(file_path, bytes):
                if not filename:
                    raise ValueError("Filename required for bytes input")
                return self._process_uploaded_bytes(file_path, filename, extract_images, use_ocr, chunk_text)
            
            # Handle file path input
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            
            file_type = self.get_file_type(file_path)
            if not file_type:
                raise ValueError(f"Unsupported file type: {file_path.suffix}")
            
            logger.info(f"Processing {file_type} file: {file_path.name}")
            
            # Route to appropriate processor
            if file_type == 'pdf':
                return self._process_pdf(file_path, extract_images, use_ocr, chunk_text)
            elif file_type == 'document':
                return self._process_document_file(file_path, chunk_text, filename)
            elif file_type == 'spreadsheet':
                return self._process_spreadsheet(file_path, chunk_text, filename)
            elif file_type == 'image':
                return self._process_image_file(file_path, use_ocr, filename)
            else:
                raise ValueError(f"Unsupported file type: {file_type}")
                
        except Exception as e:
            logger.error(f"Error processing document {filename or file_path}: {str(e)}")
            raise
    
    def _process_uploaded_bytes(self, 
                               file_bytes: bytes, 
                               filename: str,
                               extract_images: bool,
                               use_ocr: bool,
                               chunk_text: bool) -> pd.DataFrame:
        """Process uploaded file bytes."""
        file_type = self.get_file_type(filename)
        
        if file_type == 'pdf':
            df = create_dataframe_from_pdf(
                file_bytes, 
                filename=filename,
                extract_images=extract_images,
                use_ocr=use_ocr
            )
            
            # Fix field mapping: PDF extractor uses 'text' but vector store expects 'content'
            if not df.empty and 'text' in df.columns:
                df['content'] = df['text']
                df = df.drop('text', axis=1)
            
            # Handle large documents by chunking if needed
            if not df.empty and chunk_text:
                df = self._chunk_large_pdf_content(df)
            
            return df
        else:
            # Save bytes to temporary file for processing
            with tempfile.NamedTemporaryFile(suffix=Path(filename).suffix, delete=False) as tmp_file:
                tmp_file.write(file_bytes)
                tmp_path = tmp_file.name
            
            try:
                result = self.process_document(tmp_path, filename, extract_images, use_ocr, chunk_text)
                return result
            finally:
                os.unlink(tmp_path)
    
    def _process_pdf(self, 
                    file_path: Path, 
                    extract_images: bool,
                    use_ocr: bool,
                    chunk_text: bool) -> pd.DataFrame:
        """Process PDF files using existing infrastructure."""
        # Read file bytes for process_uploaded_pdf
        with open(file_path, 'rb') as f:
            file_bytes = f.read()
        
        df = process_uploaded_pdf(
            file_bytes,
            filename=file_path.name,
            extract_images=extract_images,
            use_ocr=use_ocr
        )
        
        # Fix field mapping: PDF extractor uses 'text' but vector store expects 'content'
        if not df.empty and 'text' in df.columns:
            df['content'] = df['text']
            df = df.drop('text', axis=1)
        
        # Handle large documents by chunking if needed
        if not df.empty and chunk_text:
            df = self._chunk_large_pdf_content(df)
        
        return df
    
    def _chunk_large_pdf_content(self, df: pd.DataFrame) -> pd.DataFrame:
        """Chunk large PDF content into smaller, searchable pieces."""
        from src.processors.data_extractor.context_reduction import chunk_text_by_tokens, get_token_count
        
        chunked_data = []
        max_tokens = 1500  # Optimal size for search and context
        
        for _, row in df.iterrows():
            content = row.get('content', '')
            token_count = get_token_count(content)
            
            # If content is large, chunk it
            if token_count > max_tokens:
                chunks = chunk_text_by_tokens(content, max_tokens, overlap_tokens=200)
                
                for i, chunk in enumerate(chunks):
                    chunked_row = row.copy()
                    chunked_row['content'] = chunk
                    chunked_row['token_count'] = get_token_count(chunk)
                    chunked_row['page'] = f"{row.get('page', 1)}.{i+1}"  # Add sub-page numbering
                    chunked_row['metadata'] = {
                        **row.get('metadata', {}),
                        'is_chunked': True,
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'original_page': row.get('page', 1)
                    }
                    chunked_data.append(chunked_row)
            else:
                # Keep small content as-is
                chunked_data.append(row)
        
        return pd.DataFrame(chunked_data)
    
    def _process_document_file(self, file_path: Path, chunk_text: bool, original_filename: str = None) -> pd.DataFrame:
        """Process DOC/DOCX/TXT files."""
        try:
            if file_path.suffix.lower() in ['.doc', '.docx']:
                text_content = self._extract_docx_content(file_path)
            else:  # .txt
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    text_content = f.read()
            
            # Create structured data
            data = []
            
            if chunk_text and len(text_content) > settings.MAX_TOKENS_PER_CHUNK:
                # Chunk large text
                chunks = chunk_text_by_tokens(
                    text_content, 
                    settings.MAX_TOKENS_PER_CHUNK,
                    overlap_tokens=200
                )
                
                for i, chunk in enumerate(chunks):
                    data.append({
                        'source': original_filename or file_path.name,
                        'page': i + 1,
                        'content_type': 'text',
                        'content': chunk,
                        'token_count': get_token_count(chunk),
                        'metadata': {
                            'chunk_index': i,
                            'total_chunks': len(chunks),
                            'file_type': file_path.suffix.lower()
                        }
                    })
            else:
                # Single chunk
                data.append({
                    'source': original_filename or file_path.name,
                    'page': 1,
                    'content_type': 'text',
                    'content': text_content,
                    'token_count': get_token_count(text_content),
                    'metadata': {
                        'file_type': file_path.suffix.lower(),
                        'file_size': file_path.stat().st_size
                    }
                })
            
            return pd.DataFrame(data)
            
        except Exception as e:
            logger.error(f"Error processing document file {file_path}: {str(e)}")
            raise
    
    def _extract_docx_content(self, file_path: Path) -> str:
        """Extract text content from DOC/DOCX files."""
        try:
            from docx import Document
            doc = Document(file_path)
            
            # Extract paragraphs
            paragraphs = []
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    paragraphs.append(paragraph.text)
            
            # Extract tables
            tables_text = []
            for table in doc.tables:
                table_data = []
                for row in table.rows:
                    row_data = [cell.text.strip() for cell in row.cells]
                    table_data.append(' | '.join(row_data))
                tables_text.append('\n'.join(table_data))
            
            # Combine all content
            content = '\n\n'.join(paragraphs)
            if tables_text:
                content += '\n\nTables:\n' + '\n\n'.join(tables_text)
            
            return content
            
        except ImportError:
            logger.warning("python-docx not available, treating as plain text")
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
    
    def _process_spreadsheet(self, file_path: Path, chunk_text: bool, original_filename: str = None) -> pd.DataFrame:
        """Process CSV/Excel files."""
        try:
            # Read spreadsheet
            if file_path.suffix.lower() == '.csv':
                df = pd.read_csv(file_path)
            else:  # Excel files
                df = pd.read_excel(file_path)
            
            # Convert to structured format
            data = []
            
            # Add summary of the spreadsheet
            summary = f"Spreadsheet with {len(df)} rows and {len(df.columns)} columns.\n"
            summary += f"Columns: {', '.join(df.columns)}\n\n"
            
            # Add sample data
            if len(df) > 0:
                summary += "Sample data:\n"
                summary += df.head().to_string(index=False)
            
            data.append({
                'source': original_filename or file_path.name,
                'page': 1,
                'content_type': 'table_summary',
                'content': summary,
                'token_count': get_token_count(summary),
                'metadata': {
                    'file_type': file_path.suffix.lower(),
                    'rows': len(df),
                    'columns': len(df.columns),
                    'column_names': list(df.columns)
                }
            })
            
            # Add detailed table data if not too large
            if len(df) <= 1000:  # Reasonable limit
                table_content = df.to_string(index=False)
                data.append({
                    'source': original_filename or file_path.name,
                    'page': 2,
                    'content_type': 'table_data',
                    'content': table_content,
                    'token_count': get_token_count(table_content),
                    'metadata': {
                        'file_type': file_path.suffix.lower(),
                        'data_type': 'full_table'
                    }
                })
            
            return pd.DataFrame(data)
            
        except Exception as e:
            logger.error(f"Error processing spreadsheet {file_path}: {str(e)}")
            raise
    
    def _process_image_file(self, file_path: Path, use_ocr: bool, original_filename: str = None) -> pd.DataFrame:

        try:
            data = []

        # Load image
            with Image.open(file_path) as img:
                if img.mode != "RGB":
                    img = img.convert("RGB")

            # Metadata
                width, height = img.size
                file_size = file_path.stat().st_size

            # -----------------------------
            # 1. Image Captioning (BLIP)
            # -----------------------------
                description = "Image file"
                try:
                    if hasattr(self, "image_summarizer") and self.image_summarizer is not None:
                        description = self.image_summarizer.summarize_image(
                            img, "Describe this image in detail."
                        )
                    else:
                        from src.processors.data_summarization.context_summarization import EnhancedImageSummarizer
                        image_summarizer = EnhancedImageSummarizer()
                        description = image_summarizer.summarize_image(
                            img, "Describe this image in detail."
                        )
                except Exception as e:
                    logger.warning(f"BLIP captioning failed: {e}")

            # -----------------------------
            # 2. OCR Text Extraction
            # -----------------------------
                ocr_text = ""
                ocr_method = "none"
                ocr_confidence = 0.0
                
                if use_ocr:
                    try:
                        ocr_result_raw = self.ocr_processor.extract_text_from_image(img)
                        logger.info(f"OCR result for {file_path}: {ocr_result_raw}")
                        
                        # Extract text and metadata from OCR result
                        if isinstance(ocr_result_raw, dict):
                            ocr_text = (ocr_result_raw.get("text") or "").strip()
                            ocr_method = ocr_result_raw.get("method", "unknown")
                            ocr_confidence = ocr_result_raw.get("confidence", 0.0)
                        elif isinstance(ocr_result_raw, str):
                            ocr_text = ocr_result_raw.strip()
                            ocr_method = "legacy"
                            ocr_confidence = 0.5
                        else:
                            try:
                                ocr_text = str(ocr_result_raw or "").strip()
                                ocr_method = "fallback"
                                ocr_confidence = 0.3
                            except Exception:
                                ocr_text = ""
                                ocr_method = "failed"
                                ocr_confidence = 0.0
                                
                    except Exception as e:
                        logger.warning(f"OCR failed for image {file_path}: {e}")
                        ocr_text = ""
                        ocr_method = "error"
                        ocr_confidence = 0.0

            # -----------------------------
            # 3. Create separate entries for OCR text and image description
            # -----------------------------
                base_meta = {
                    "file_type": file_path.suffix.lower(),
                    "width": int(width),
                    "height": int(height),
                    "file_size": int(file_size),
                    "ocr_method": ocr_method,
                    "ocr_confidence": ocr_confidence,
                }

                # Priority 1: Pure OCR text (if available)
                if ocr_text:
                    ocr_meta = {
                        **base_meta,
                        "has_ocr_text": True,
                        "has_caption": False,
                        "text_extraction_successful": True,
                        "content_source": "ocr"
                    }
                    
                    data.append({
                        "source": original_filename or file_path.name,
                        "page": 1,
                        "content_type": "text",  # Store OCR as text, not image
                        "content": ocr_text,
                        "token_count": get_token_count(ocr_text),
                        "metadata": ocr_meta,
                    })

                # Priority 2: Image description (if available and no OCR or as supplement)
                if description and description != "Image file":
                    desc_meta = {
                        **base_meta,
                        "has_ocr_text": bool(ocr_text),
                        "has_caption": True,
                        "text_extraction_successful": True,
                        "content_source": "image_caption"
                    }
                    
                    data.append({
                        "source": original_filename or file_path.name,
                        "page": 1,
                        "content_type": "image",
                        "content": f"Image description: {description}",
                        "token_count": get_token_count(description),
                        "metadata": desc_meta,
                    })

                # Fallback: If neither OCR nor description available
                if not ocr_text and (not description or description == "Image file"):
                    fallback_meta = {
                        **base_meta,
                        "has_ocr_text": False,
                        "has_caption": False,
                        "text_extraction_successful": False,
                        "content_source": "none"
                    }
                    
                    data.append({
                        "source": original_filename or file_path.name,
                        "page": 1,
                        "content_type": "image",
                        "content": "Image file (no text could be extracted)",
                        "token_count": 10,
                        "metadata": fallback_meta,
                    })

            return pd.DataFrame(data)

        except Exception as e:
            logger.error(f"Error processing image {file_path}: {str(e)}")
            raise

    
    def process_multiple_documents(self, 
                                  file_paths: List[Union[str, Path]], 
                                  **kwargs) -> pd.DataFrame:
        """Process multiple documents and combine results."""
        all_data = []
        
        for file_path in file_paths:
            try:
                df = self.process_document(file_path, **kwargs)
                all_data.append(df)
                logger.info(f"Successfully processed: {file_path}")
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {str(e)}")
                continue
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            logger.info(f"Combined {len(all_data)} documents into {len(combined_df)} content chunks")
            return combined_df
        else:
            logger.warning("No documents were successfully processed")
            return pd.DataFrame()

# Global document processor instance
document_processor = DocumentProcessor()

def process_uploaded_file(file_bytes: bytes, filename: str, **kwargs) -> pd.DataFrame:
    """Convenience function for processing uploaded files."""
    return document_processor.process_document(file_bytes, filename=filename, **kwargs)

def process_file_path(file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """Convenience function for processing file paths."""
    return document_processor.process_document(file_path, **kwargs)

if __name__ == "__main__":
    # Test the document processor
    print("Document Processor ready for testing")
    print(f"Supported file types: {SUPPORTED_FILE_TYPES}")
    print("Document Processor ready for testing")
    print(f"Supported file types: {SUPPORTED_FILE_TYPES}")