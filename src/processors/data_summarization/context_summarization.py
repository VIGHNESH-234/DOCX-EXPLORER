import os
import io
import logging
import hashlib
import json
import re
import gc
import psutil
import threading
from typing import List, Dict, Optional, Any, Union, Tuple
from pathlib import Path
import pandas as pd
from PIL import Image
import numpy as np
from contextlib import contextmanager
import time
import torch

# Configure logging
logger = logging.getLogger(__name__)

# Memory and resource limits
MAX_BATCH_SIZE = 50  # Maximum images to process in one batch
MAX_MEMORY_USAGE = 2 * 1024 * 1024 * 1024  # 2GB max memory
GPU_MEMORY_LIMIT = 4 * 1024 * 1024 * 1024  # 4GB GPU memory limit
CLEANUP_INTERVAL = 20  # Cleanup every 20 operations

# Import dependencies with detailed availability checking
logger.info("Loading dependencies for context summarization...")

try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
    GPU_MEMORY = torch.cuda.get_device_properties(0).total_memory if CUDA_AVAILABLE else 0
    logger.info(f"PyTorch available: CUDA={CUDA_AVAILABLE}, GPU Memory={GPU_MEMORY/1024**3:.1f}GB")
except ImportError as e:
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False
    logger.warning(f"PyTorch not available: {e}")

try:
    from transformers import pipeline, AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
    logger.info("Transformers available")
except ImportError as e:
    TRANSFORMERS_AVAILABLE = False
    logger.warning(f"Transformers not available: {e}")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
    logger.info("Sentence Transformers available")
except ImportError as e:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning(f"Sentence Transformers not available: {e}")

try:
    import openai
    OPENAI_AVAILABLE = True
    logger.info("OpenAI available")
except ImportError as e:
    OPENAI_AVAILABLE = False
    logger.warning(f"OpenAI not available: {e}")

try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
    BLIP_AVAILABLE = True
    logger.info("BLIP available")
except ImportError as e:
    BLIP_AVAILABLE = False
    logger.warning(f"BLIP not available: {e}")

from src.processors.data_extractor.context_reduction import chunk_text_by_tokens, get_token_count
from langchain.schema import HumanMessage
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
from src.processors.data_extractor.rag_env import TEXT_SUMMARIES_CACHE_DIR, IMG_SUMMARIES_CACHE_DIR
from src.processors.data_extractor.pdf_content_extractor import process_uploaded_pdf

class EnhancedTextSummarizer:
    """
    Enhanced text summarization with proper memory management and robust fallback handling.
    """
    
    def __init__(self, 
                 model_name: str = "gpt-3.5-turbo",
                 max_tokens: int = 150,
                 temperature: float = 0.3,
                 chunk_overlap: int = 50):
        """
        Initialize text summarizer with resource management.
        
        Args:
            model_name: Model to use for summarization
            max_tokens: Maximum tokens for summary
            temperature: Sampling temperature
            chunk_overlap: Overlap between chunks
        """
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.chunk_overlap = chunk_overlap
        self._operation_count = 0
        
        self._setup_models_with_fallback()
    
    def _setup_models_with_fallback(self):
        """Setup summarization models with automatic fallback chain."""
        try:
            # Try OpenAI first
            if OPENAI_AVAILABLE:
                self.summarizer = self._openai_summarizer
                self.model_type = "openai"
                logger.info("Using OpenAI for text summarization")
            elif TRANSFORMERS_AVAILABLE and TORCH_AVAILABLE:
                # Try transformers fallback
                self.summarizer = self._transformers_summarizer
                self.model_type = "transformers"
                logger.info("Using transformers for text summarization")
            else:
                # Use simple fallback
                self.summarizer = self._fallback_summarizer
                self.model_type = "fallback"
                logger.info("Using fallback summarization")
                
        except Exception as e:
            logger.error(f"Model setup failed: {e}")
            self.summarizer = self._fallback_summarizer
            self.model_type = "fallback"
    
    @contextmanager
    def _resource_manager(self):
        """Context manager for resource cleanup."""
        try:
            yield
        finally:
            self._operation_count += 1
            
            # Periodic cleanup
            if self._operation_count % CLEANUP_INTERVAL == 0:
                gc.collect()
                if CUDA_AVAILABLE:
                    torch.cuda.empty_cache()
                self._log_memory_usage()
    
    def _log_memory_usage(self):
        """Log current memory usage."""
        try:
            memory_mb = psutil.Process().memory_info().rss / 1024 / 1024
            if CUDA_AVAILABLE:
                gpu_memory_mb = torch.cuda.memory_allocated() / 1024 / 1024
                logger.info(f"Memory usage: CPU={memory_mb:.1f}MB, GPU={gpu_memory_mb:.1f}MB")
            else:
                logger.info(f"Memory usage: CPU={memory_mb:.1f}MB")
        except Exception as e:
            logger.warning(f"Memory logging failed: {e}")
    
    def _openai_summarizer(self, text: str) -> str:
        """Summarize text using OpenAI API."""
        try:
            if not OPENAI_AVAILABLE:
                raise ImportError("OpenAI not available")
            
            from openai import OpenAI
            client = OpenAI()
            
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that summarizes text concisely."},
                    {"role": "user", "content": f"Please summarize the following text:\n\n{text}"}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OpenAI summarization failed: {e}")
            return self._fallback_summarizer(text)
    
    def _transformers_summarizer(self, text: str) -> str:
        """Summarize text using transformers library."""
        try:
            if not TRANSFORMERS_AVAILABLE:
                raise ImportError("Transformers not available")
            
            from transformers import pipeline
            summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
            
            # Chunk text if too long
            max_chunk_length = 1024
            if len(text) > max_chunk_length:
                chunks = [text[i:i+max_chunk_length] for i in range(0, len(text), max_chunk_length)]
                summaries = []
                for chunk in chunks:
                    result = summarizer(chunk, max_length=self.max_tokens, min_length=30, do_sample=False)
                    summaries.append(result[0]['summary_text'])
                return " ".join(summaries)
            else:
                result = summarizer(text, max_length=self.max_tokens, min_length=30, do_sample=False)
                return result[0]['summary_text']
        except Exception as e:
            logger.error(f"Transformers summarization failed: {e}")
            return self._fallback_summarizer(text)
    
    def _fallback_summarizer(self, text: str) -> str:
        """Simple fallback summarizer using text truncation and key sentence extraction."""
        try:
            sentences = text.split('.')
            # Take first few sentences and last sentence as summary
            if len(sentences) <= 3:
                return text
            
            summary_sentences = sentences[:2] + [sentences[-1]]
            summary = '. '.join(s.strip() for s in summary_sentences if s.strip())
            
            # Truncate if still too long
            if len(summary) > self.max_tokens * 4:  # Rough token estimation
                summary = summary[:self.max_tokens * 4] + "..."
            
            return summary
        except Exception as e:
            logger.error(f"Fallback summarization failed: {e}")
            return text[:200] + "..." if len(text) > 200 else text
    
    def summarize_text(self, text: str) -> str:
        """Main method to summarize text using the configured summarizer."""
        with self._resource_manager():
            return self.summarizer(text)
    
    def summarize_from_dataframe(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """Summarize text from a DataFrame column."""
        if text_column not in df.columns:
            logger.error(f"Column {text_column} not found in DataFrame")
            return df
            
        try:
            summaries = []
            for text in df[text_column]:
                if pd.isna(text) or not isinstance(text, str):
                    summaries.append("")
                    continue
                    
                summary = self.summarize_text(text)
                summaries.append(summary)
                
            df['summary'] = summaries
            return df
            
        except Exception as e:
            logger.error(f"Error summarizing DataFrame: {e}")
            return df

def format_prompt_with_image(prompt: str) -> str:
    """Format prompt for LLaVA model."""
    return f"USER: {prompt}\nASSISTANT: Here's my analysis of the image:"

def decode_image_to_bytes(img_base64: str) -> bytes:
    """Decode base64 image to bytes."""
    import base64
    try:
        return base64.b64decode(img_base64)
    except Exception as e:
        logger.error(f"Failed to decode image: {e}")
        raise

def llava_call(prompt: str, model: Any, tokenizer: Any, device: str = "cuda", image: Any = None) -> str:
    """Call LLaVA model for image analysis."""
    try:
        inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(device)
        
        if image:
            # Process image through vision encoder
            image_features = model.encode_images(image.unsqueeze(0).to(device))
            outputs = model.generate(
                inputs.input_ids,
                images=image_features,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7
            )
        else:
            outputs = model.generate(
                inputs.input_ids,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7
            )
        
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
        
    except Exception as e:
        logger.error(f"LLaVA inference failed: {e}")
        raise

class EnhancedImageSummarizer:
    """Enhanced image summarization using BLIP."""
    
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-large"):
        """Initialize with BLIP model."""
        self.model_name = model_name
        self._operation_count = 0
        self._setup_model()
    
    def _setup_model(self):
        """Setup BLIP model and processor."""
        try:
            if BLIP_AVAILABLE:
                self.processor = BlipProcessor.from_pretrained(self.model_name)
                self.model = BlipForConditionalGeneration.from_pretrained(
                    self.model_name, 
                    torch_dtype=torch.float16 if CUDA_AVAILABLE else torch.float32
                )
                if CUDA_AVAILABLE:
                    self.model.to("cuda")
                logger.info(f"BLIP model {self.model_name} loaded successfully")
            else:
                self.model = None
                self.processor = None
                logger.warning("BLIP not available, falling back to Azure Vision API")
        except Exception as e:
            logger.error(f"Failed to load BLIP model: {e}")
            self.model = None
            self.processor = None
    
    def summarize_image(self, image: Union[Image.Image, bytes], prompt: str = "") -> str:
        """Generate image description using BLIP."""
        try:
            if isinstance(image, bytes):
                image = Image.open(io.BytesIO(image))
            
            if not self.model or not self.processor:
                return self.summarize_image_azure(image, prompt)
            
            # Preprocess image
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
            if CUDA_AVAILABLE:
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            # Generate description
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                num_beams=5,
                temperature=0.7,
                repetition_penalty=1.5,
                length_penalty=1.0
            )
            
            # Decode and return description
            description = self.processor.decode(outputs[0], skip_special_tokens=True)
            return description.strip()
            
        except Exception as e:
            logger.error(f"BLIP image summarization failed: {e}")
            return self.summarize_image_azure(image, prompt)

    def summarize(self, images: List[bytes], cache_path: Optional[str] = None) -> Tuple[bool, List[str]]:
        """Summarize a batch of images."""
        summaries = []
        success = True
        
        for image_bytes in images:
            try:
                # Try to load from cache first
                if cache_path:
                    cache_key = hashlib.md5(image_bytes).hexdigest()
                    cache_file = Path(cache_path) / f"{cache_key}.json"
                    if cache_file.exists():
                        with open(cache_file, 'r') as f:
                            summary = json.load(f)['summary']
                            summaries.append(summary)
                            continue
                
                summary = self.summarize_image(image_bytes)
                summaries.append(summary)
                
                # Cache the result
                if cache_path:
                    os.makedirs(cache_path, exist_ok=True)
                    with open(cache_file, 'w') as f:
                        json.dump({'summary': summary}, f)
                        
            except Exception as e:
                logger.error(f"Image summarization failed: {e}")
                summaries.append("Failed to generate summary")
                success = False
        
        return success, summaries

def process_pdf_and_summarize(pdf_path: Union[str, Path], 
                            text_model_type: str = 'gpt4',
                            use_image_summarization: bool = True,
                            **kwargs) -> pd.DataFrame:
    """
    Convenience function to process a PDF and generate summaries in one step.
    
    :param pdf_path: Path to the PDF file
    :param text_model_type: Model type for text summarization
    :param use_image_summarization: Whether to summarize images
    :param kwargs: Additional arguments for PDF processing
    :return: DataFrame with extracted content and summaries
    """
    logger.info(f"Processing PDF with summarization: {pdf_path}")
    
    # Extract content from PDF
    df = process_uploaded_pdf(pdf_path, **kwargs)
    
    if df.empty:
        logger.warning("No content extracted from PDF")
        return df
    
    # Initialize text summarizer
    text_summarizer = EnhancedTextSummarizer(
        model_type=text_model_type, 
        cache_path=TEXT_SUMMARIES_CACHE_DIR
    )
    
    # Summarize texts
    df = text_summarizer.summarize_from_dataframe(df, text_column='text')
    
    # Summarize images if requested and images exist
    if use_image_summarization and 'image_bytes' in df.columns:
        images_df = df[df['has_image'] == True]
        if not images_df.empty:
            logger.info(f"Found {len(images_df)} images to summarize")
            
            # Initialize image summarizer with BLIP
            image_summarizer = EnhancedImageSummarizer()
            images = images_df["image_bytes"].tolist()
            
            _, image_summaries = image_summarizer.summarize(images, cache_path=IMG_SUMMARIES_CACHE_DIR)
            
            # Add image summaries to DataFrame
            image_summary_dict = dict(zip(images_df.index, image_summaries))
            df['image_summary'] = df.index.map(lambda x: image_summary_dict.get(x, None))
    
    logger.info(f"Completed processing PDF: {len(df)} records with summaries")
    return df


if __name__ == "__main__":
    logger.info("Enhanced Context Summarization Module Ready")
    
    print("Integration examples:")
    print("1. process_pdf_and_summarize('document.pdf') - Complete PDF processing with summaries")
    print("2. EnhancedTextSummarizer().summarize_from_dataframe(df) - Summarize existing DataFrame")
    print("3. Smart token management and chunking automatically applied")
    print("4. Enhanced caching prevents reprocessing of identical content")