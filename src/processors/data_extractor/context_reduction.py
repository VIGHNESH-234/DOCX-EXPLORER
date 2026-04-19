import os
import re
import sys
from typing import List, Optional, Union, Tuple
from pathlib import Path
import logging
import threading
from functools import lru_cache

# Initialize logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import tokenizer libraries with graceful fallbacks
TIKTOKEN_AVAILABLE = False
TRANSFORMERS_AVAILABLE = False

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
    logger.info("tiktoken library loaded successfully")
except ImportError:
    logger.info("tiktoken not available - will use fallback tokenization")

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
    logger.info("transformers library loaded successfully")
except ImportError:
    logger.info("transformers not available - will use fallback tokenization")

# Thread-safe tokenizer cache
_tokenizer_cache = {}
_cache_lock = threading.Lock()

def get_tokenizer(model_name: str = "gpt-3.5-turbo"):
    """
    Get a tokenizer instance with caching to avoid repeated loading.
    Enhanced with better fallback handling.
    
    :param model_name: Name of the model to get tokenizer for
    :return: Tokenizer instance or None if all methods fail
    """
    with _cache_lock:
        if model_name not in _tokenizer_cache:
            try:
                # Try tiktoken first for OpenAI models
                if model_name.startswith("gpt-") and TIKTOKEN_AVAILABLE:
                    import tiktoken  # Ensure tiktoken is imported in this scope
                    _tokenizer_cache[model_name] = tiktoken.encoding_for_model(model_name)
                    logger.info(f"Loaded tiktoken tokenizer for {model_name}")
                # Try transformers for other models
                elif TRANSFORMERS_AVAILABLE:
                    from transformers import AutoTokenizer  # Ensure AutoTokenizer is imported in this scope
                    _tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(model_name)
                    logger.info(f"Loaded transformers tokenizer for {model_name}")
                else:
                    # No tokenizer libraries available - use None to trigger fallback
                    _tokenizer_cache[model_name] = None
                    logger.warning(f"No tokenizer libraries available for {model_name}")
                    
            except Exception as e:
                logger.warning(f"Failed to load tokenizer for {model_name}: {e}")
                # Try a simple fallback
                if TIKTOKEN_AVAILABLE:
                    try:
                        import tiktoken  # Ensure tiktoken is imported before use
                        _tokenizer_cache[model_name] = tiktoken.get_encoding("cl100k_base")
                        logger.info(f"Using cl100k_base encoding as fallback for {model_name}")
                    except:
                        _tokenizer_cache[model_name] = None
                else:
                    _tokenizer_cache[model_name] = None
        
        return _tokenizer_cache[model_name]


@lru_cache(maxsize=1000)
def get_token_count(text: str, model_name: str = "gpt-3.5-turbo") -> int:
    """
    Get the length of a text in tokens for a specific model.
    Enhanced with better fallback handling and caching.
    
    :param text: The text to count the tokens
    :param model_name: The model to use for tokenization
    :return: The number of tokens
    """
    if not text or not isinstance(text, str):
        return 0
    
    # Clean text for consistent tokenization
    text = text.strip()
    if not text:
        return 0
    
    try:
        tokenizer = get_tokenizer(model_name)
        
        if tokenizer is None:
            # Use improved estimation based on actual patterns
            return _accurate_token_estimate(text)
        
        if hasattr(tokenizer, 'encode'):  # tiktoken tokenizer
            return len(tokenizer.encode(text))
        else:  # transformers tokenizer
            return len(tokenizer.encode(text))
            
    except Exception as e:
        logger.warning(f"Token counting failed for model {model_name}: {e}")
        return _accurate_token_estimate(text)


def _accurate_token_estimate(text: str) -> int:
    """
    Accurate token estimation using multiple heuristics and language patterns.
    
    :param text: Text to estimate tokens for
    :return: Estimated token count
    """
    if not text:
        return 0
    
    # Multi-language token estimation based on research data
    text = text.strip()
    
    # Character patterns for different languages
    char_patterns = {
        'en': {'chars_per_token': 4.0, 'words_per_token': 1.3},
        'zh': {'chars_per_token': 1.8, 'words_per_token': 2.5},  # Chinese
        'ja': {'chars_per_token': 2.0, 'words_per_token': 2.2},  # Japanese
        'ko': {'chars_per_token': 2.2, 'words_per_token': 2.0},  # Korean
        'de': {'chars_per_token': 3.8, 'words_per_token': 1.4},  # German
        'fr': {'chars_per_token': 3.9, 'words_per_token': 1.35},  # French
        'es': {'chars_per_token': 3.7, 'words_per_token': 1.3},  # Spanish
    }
    
    # Detect language based on character patterns
    lang = _detect_language(text)
    patterns = char_patterns.get(lang, char_patterns['en'])
    
    words = len(text.split())
    chars = len(text)
    
    # Calculate both estimates and use weighted average
    char_estimate = chars / patterns['chars_per_token']
    word_estimate = words * patterns['words_per_token']
    
    # Weight towards word-based for longer texts, char-based for shorter
    if words > 5:
        return int((word_estimate * 0.7 + char_estimate * 0.3) + 0.5)
    else:
        return int((char_estimate * 0.7 + word_estimate * 0.3) + 0.5)


def _detect_language(text: str) -> str:
    """
    Detect language based on Unicode character ranges.
    
    :param text: Text to analyze
    :return: Language code
    """
    if not text:
        return 'en'
    
    # Check for CJK characters
    cjk_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
    if cjk_chars > len(text) * 0.1:
        return 'zh'
    
    # Check for Japanese kana
    japanese_chars = sum(1 for char in text if '\u3040' <= char <= '\u30ff')
    if japanese_chars > len(text) * 0.1:
        return 'ja'
    
    # Check for Korean
    korean_chars = sum(1 for char in text if '\uac00' <= char <= '\ud7af')
    if korean_chars > len(text) * 0.1:
        return 'ko'
    
    return 'en'


def clear_token_cache():
    """
    Clear the token counting cache to free memory.
    """
    get_token_count.cache_clear()
    logger.info("Token counting cache cleared")


def smart_truncate_to_token_count(text: str, token_count: int, model_name: str = "openai-gpt", 
                                preserve_sentences: bool = True, preserve_words: bool = True) -> str:
    """
    Intelligently truncate text to approximately match a target token count.
    
    :param text: The text to truncate
    :param token_count: Target token count
    :param model_name: The model to use for tokenization
    :param preserve_sentences: Try to keep complete sentences when possible
    :param preserve_words: Try to keep complete words when possible
    :return: Truncated text
    """
    if not text or token_count <= 0:
        return ""
    
    current_token_count = get_token_count(text, model_name)
    
    # If already within target, return as-is
    if current_token_count <= token_count:
        return text
    
    # Initial approximation (conservative)
    token_ratio = (token_count * 0.9) / current_token_count
    char_length = int(len(text) * token_ratio)
    
    # Iterative refinement
    max_iterations = 8
    tolerance = 0.05  # 5% tolerance

    truncated_text = text[:char_length]  # Ensure truncated_text is always initialized

    for i in range(max_iterations):
        truncated_text = text[:char_length]
        current_tokens = get_token_count(truncated_text, model_name)
        
        # Check if within acceptable range
        if token_count * (1 - tolerance) <= current_tokens <= token_count:
            break
            
        # Calculate correction factor
        if current_tokens > 0:
            correction_factor = token_count / current_tokens
            char_length = int(char_length * correction_factor * 0.95)  # Be slightly conservative
        else:
            char_length = int(char_length * 0.5)
        
        # Safety bounds
        char_length = max(1, min(char_length, len(text)))
    
    # Apply smart truncation rules
    if preserve_sentences or preserve_words:
        truncated_text = _apply_smart_truncation(truncated_text, preserve_sentences, preserve_words)
    
    return truncated_text


def _apply_smart_truncation(text: str, preserve_sentences: bool, preserve_words: bool) -> str:
    """
    Apply smart truncation rules to avoid cutting mid-sentence or mid-word.
    
    :param text: Text to apply smart truncation to
    :param preserve_sentences: Whether to preserve sentence boundaries
    :param preserve_words: Whether to preserve word boundaries
    :return: Smartly truncated text
    """
    if not text:
        return text
    
    if preserve_sentences:
        # Find the last complete sentence
        sentence_endings = ['.', '!', '?', '\n\n']
        last_sentence_end = -1
        
        for ending in sentence_endings:
            pos = text.rfind(ending)
            if pos > last_sentence_end:
                last_sentence_end = pos
        
        if last_sentence_end > len(text) * 0.7:  # Only if we don't lose too much content
            return text[:last_sentence_end + 1].strip()
    
    if preserve_words:
        # Find the last complete word
        last_space = text.rfind(' ')
        if last_space > len(text) * 0.8:  # Only if we don't lose too much content
            return text[:last_space].strip()
    
    return text.strip()

def _find_optimal_chunk_boundary(text: str, max_tokens: int, model_name: str, preserve_sentences: bool) -> int:
    """Find optimal position to split text to stay under token limit."""
    if not text:
        return 0
        
    # Binary search for chunk boundary
    left, right = 0, len(text)
    while left < right:
        mid = (left + right + 1) // 2
        chunk = text[:mid]
        tokens = get_token_count(chunk, model_name)
        
        if tokens <= max_tokens:
            left = mid
        else:
            right = mid - 1
            
    # Find sentence boundary if requested
    if preserve_sentences and left < len(text):
        sentences = _split_into_sentences(text[:left+1])
        if sentences:
            return len(''.join(sentences[:-1]))
            
    return left


def chunk_text_by_tokens(text: str, max_tokens: int, model_name: str = "openai-gpt", 
                        overlap_tokens: int = 0, preserve_sentences: bool = True) -> List[str]:
    """
    Split text into chunks based on token count with optional overlap and anti-loop protection.
    
    :param text: Text to chunk
    :param max_tokens: Maximum tokens per chunk
    :param model_name: Model to use for tokenization
    :param overlap_tokens: Number of tokens to overlap between chunks
    :param preserve_sentences: Try to preserve sentence boundaries
    :return: List of text chunks
    """
    if not text or max_tokens <= 0:
        return []
    
    # Safety limits to prevent infinite loops
    MAX_CHUNKS = 1000
    MIN_CHUNK_SIZE = 100  # characters
    
    try:
        total_tokens = get_token_count(text, model_name)
        if total_tokens <= max_tokens:
            return [text]
        
        chunks = []
        processed_chars = 0
        total_processed = 0
        
        while processed_chars < len(text) and len(chunks) < MAX_CHUNKS:
            remaining_text = text[processed_chars:]
            
            # Binary search for optimal chunk boundary
            chunk_end = _find_optimal_chunk_boundary(
                remaining_text, max_tokens, model_name, preserve_sentences
            )
            
            # You need to define 'chunk' and 'start' here, or update logic accordingly.
            # For now, let's assume chunk_end is the character index for the end of the chunk.
            chunk = remaining_text[:chunk_end]
            if chunk:
                chunks.append(chunk)
                processed_chars += len(chunk)
                
                # Handle overlap
                if overlap_tokens > 0 and processed_chars < len(text):
                    overlap_chars = int(overlap_tokens * 4)
                    processed_chars = max(0, processed_chars - overlap_chars)
            else:
                break
    except Exception as e:
        logger.warning(f"Error during chunking: {e}")
        return []
    
    return [chunk for chunk in chunks if chunk.strip()]


def _split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using basic rules.
    
    :param text: Text to split
    :return: List of sentences
    """
    # Simple sentence splitting - can be improved with more sophisticated NLP
    sentence_endings = r'[.!?]+[\s]*'
    sentences = re.split(sentence_endings, text)
    
    # Clean up and filter empty sentences
    sentences = [s.strip() for s in sentences if s.strip()]
    
    return sentences


def estimate_tokens_from_chars(char_count: int, language: str = "en") -> int:
    """
    Estimate token count from character count based on language.
    
    :param char_count: Number of characters
    :param language: Language code (en, es, fr, etc.)
    :return: Estimated token count
    """
    # Rough estimates based on language characteristics
    ratios = {
        "en": 4.0,    # English: ~4 chars per token
        "es": 4.2,    # Spanish: slightly higher
        "fr": 4.3,    # French: slightly higher
        "de": 4.5,    # German: compound words
        "ja": 2.0,    # Japanese: more tokens per character
        "zh": 1.5,    # Chinese: more tokens per character
        "ru": 4.8,    # Russian: Cyrillic
        "ar": 3.5,    # Arabic: different script
    }
    
    ratio = ratios.get(language, 4.0)  # Default to English
    return int(char_count / ratio)


def validate_token_count(text: str, expected_tokens: int, model_name: str = "openai-gpt", 
                        tolerance: float = 0.1) -> Tuple[bool, int]:
    """
    Validate if text token count matches expected count within tolerance.
    
    :param text: Text to validate
    :param expected_tokens: Expected token count
    :param model_name: Model to use for tokenization
    :param tolerance: Acceptable tolerance (0.1 = 10%)
    :return: Tuple of (is_valid, actual_token_count)
    """
    actual_tokens = get_token_count(text, model_name)
    lower_bound = expected_tokens * (1 - tolerance)
    upper_bound = expected_tokens * (1 + tolerance)
    
    is_valid = lower_bound <= actual_tokens <= upper_bound
    return is_valid, actual_tokens


# Backward compatibility functions
def approximate_truncate_to_token_count(text: str, token_count: int) -> str:
    """
    Legacy function for backward compatibility.
    """
    return smart_truncate_to_token_count(text, token_count, preserve_sentences=False, preserve_words=True)


if __name__ == "__main__":
    # Example usage and testing
    sample_text = """
    This is a sample document with multiple sentences. It contains various types of content
    that might be found in a typical document processing scenario. The text includes 
    technical terms, proper nouns, and different sentence structures. This helps demonstrate
    how the tokenization and chunking functions work with realistic content.
    
    The improved context reduction module provides several enhancements over the original
    version including better tokenizer support, smart truncation that preserves sentence
    boundaries, and flexible chunking options with overlap support.
    """
    
    print("Context Reduction Module - Enhanced Version")
    print("=" * 50)
    
    # Test token counting
    token_count = get_token_count(sample_text)
    print(f"Sample text token count: {token_count}")
    
    # Test smart truncation
    truncated = smart_truncate_to_token_count(sample_text, 100)
    truncated_tokens = get_token_count(truncated)
    print(f"Truncated to ~100 tokens: {truncated_tokens} actual tokens")
    
    # Test chunking
    chunks = chunk_text_by_tokens(sample_text, 50, overlap_tokens=10)
    print(f"Split into {len(chunks)} chunks with overlap:")
    for i, chunk in enumerate(chunks):
        chunk_tokens = get_token_count(chunk)
        print(f"  Chunk {i+1}: {chunk_tokens} tokens")
    
    print("\nModule ready for integration with PDF content extractor!")