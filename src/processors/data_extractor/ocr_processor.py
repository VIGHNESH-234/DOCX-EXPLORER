"""
OCR Processor for scanned PDFs and images.
Provides comprehensive OCR capabilities using multiple engines with proper fallback chains.
"""

import os
import io
import logging
import hashlib
import tempfile
import gc
import time
import psutil
from typing import Any, List, Dict, Optional, Union
from pathlib import Path
import pandas as pd
from PIL import Image
import numpy as np
from contextlib import contextmanager

logger = logging.getLogger(__name__)

# Dependency availability flags
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
    TESSERACT_VERSION = None
    
    # Import settings to get configured Tesseract path
    try:
        from src.core.config import settings
        configured_path = settings.TESSERACT_PATH
    except:
        configured_path = None
    
    # Build list of paths to try (configured path first)
    tesseract_paths = []
    if configured_path and configured_path.strip():
        tesseract_paths.append(configured_path)
    
    # Add common installation paths as fallbacks
    tesseract_paths.extend([
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\{}\AppData\Local\Tesseract-OCR\tesseract.exe".format(os.getenv('USERNAME', '')),
        "tesseract"  # If it's in PATH
    ])
    
    tesseract_found = False
    for path in tesseract_paths:
        try:
            if path == "tesseract" or os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                # Test if it works
                pytesseract.get_tesseract_version()
                logger.info(f"✅ Tesseract found at: {path}")
                tesseract_found = True
                break
        except Exception as ex:
            logger.debug(f"Tesseract not found at {path}: {ex}")
            continue
    
    if not tesseract_found:
        logger.warning("⚠️ Tesseract executable not found in any checked paths")
        logger.warning(f"Please install Tesseract or set TESSERACT_PATH in config")
        # Set default path anyway for potential future use
        pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    
except Exception as e:
    TESSERACT_AVAILABLE = False
    TESSERACT_VERSION = None
    logger.warning(f"Tesseract not available: {e}")

try:
    import cv2
    OPENCV_AVAILABLE = True
    OPENCV_VERSION = cv2.__version__
    logger.info(f"OpenCV available: {OPENCV_VERSION}")
except ImportError as e:
    OPENCV_AVAILABLE = False
    logger.warning(f"OpenCV not available: {e}")

MAX_OCR_MEMORY = 1 * 1024 * 1024 * 1024  # 1 GB
TEMP_CLEANUP_INTERVAL = 100


def get_tesseract_version_safe():
    global TESSERACT_VERSION
    if not TESSERACT_AVAILABLE:
        return None
    if TESSERACT_VERSION is None:
        try:
            TESSERACT_VERSION = pytesseract.get_tesseract_version()
            logger.info(f"Tesseract version detected: {TESSERACT_VERSION}")
        except Exception as e:
            logger.warning(f"Could not get Tesseract version: {e}")
            TESSERACT_VERSION = "unknown"
    return TESSERACT_VERSION


class OCRProcessor:
    def __init__(self,
                 engine: str = "tesseract",
                 confidence_threshold: float = 0.1,  # Lower threshold for better text extraction
                 language: str = "eng",
                 preprocess_images: bool = True):
        self.engine = engine
        self.confidence_threshold = confidence_threshold
        self.language = language
        self.preprocess_images = preprocess_images
        self._operation_count = 0
        self._setup_engines_with_fallback()

    def _setup_engines_with_fallback(self):
        engines = [self.engine, "tesseract", "easyocr", "paddleocr"]
        for e in engines:
            try:
                if self._initialize_engine(e):
                    self.engine = e
                    logger.info(f"Using OCR engine: {e}")
                    return
            except Exception as ex:
                logger.warning(f"Failed to init {e}: {ex}")
        raise RuntimeError("No OCR engines available")

    def _initialize_engine(self, engine: str) -> bool:
        if engine == "tesseract" and TESSERACT_AVAILABLE:
            self.ocr_engine = self._tesseract_ocr
            return True
        elif engine == "easyocr":
            import easyocr
            self.reader = easyocr.Reader([self.language])
            self.ocr_engine = self._easyocr_ocr
            return True
        elif engine == "paddleocr":
            from paddleocr import PaddleOCR
            self.paddle = PaddleOCR(use_angle_cls=True, lang=self.language)
            self.ocr_engine = self._paddle_ocr
            return True
        return False

    @contextmanager
    def _resource_manager(self):
        try:
            yield
        finally:
            self._operation_count += 1
            if self._operation_count % TEMP_CLEANUP_INTERVAL == 0:
                gc.collect()
                self._cleanup_temp_files()

    def _cleanup_temp_files(self):
        try:
            temp_dir = tempfile.gettempdir()
            now = time.time()
            for f in os.listdir(temp_dir):
                if f.startswith("ocr_"):
                    path = os.path.join(temp_dir, f)
                    if os.path.getmtime(path) < now - 3600:
                        try:
                            os.remove(path)
                        except:
                            pass
        except Exception as e:
            logger.warning(f"Temp cleanup failed: {e}")

    def preprocess_image(self, image: Union[Image.Image, np.ndarray]) -> Image.Image:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if image.mode != "L":
            image = image.convert("L")
        if not OPENCV_AVAILABLE:
            return image
        try:
            arr = np.array(image)
            denoised = cv2.fastNlMeansDenoising(arr)
            thresh = cv2.adaptiveThreshold(
                denoised, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
            return Image.fromarray(thresh)
        except Exception as e:
            logger.warning(f"Preprocess failed: {e}")
            return image

    # --- Engine wrappers ---
    def _tesseract_ocr(self, image: Image.Image) -> List[Dict]:
        try:
            data = pytesseract.image_to_data(
                image, lang=self.language, output_type=pytesseract.Output.DICT
            )
            results = []
            for i in range(len(data['text'])):
                txt = data['text'][i].strip()
                if txt:
                    try:
                        conf = float(data['conf'][i]) / 100.0
                    except:
                        conf = 0.0
                    results.append({
                        "text": txt,
                        "confidence": conf,
                        "bbox": {
                            "x": data['left'][i],
                            "y": data['top'][i],
                            "width": data['width'][i],
                            "height": data['height'][i],
                        }
                    })
            return results
        except Exception as e:
            logger.error(f"Tesseract OCR failed: {e}")
            return []

    def _easyocr_ocr(self, image: Image.Image) -> List[Dict]:
        arr = np.array(image)
        try:
            results = self.reader.readtext(arr)
            out = []
            for bbox, text, conf in results:
                try:
                    conf = float(conf)
                except:
                    conf = 0.0
                out.append({
                    "text": text,
                    "confidence": conf,
                    "bbox": {
                        "x": int(bbox[0][0]),
                        "y": int(bbox[0][1]),
                        "width": int(bbox[2][0] - bbox[0][0]),
                        "height": int(bbox[2][1] - bbox[0][1]),
                    }
                })
            return out
        except Exception as e:
            logger.error(f"EasyOCR failed: {e}")
            return []

    def _paddle_ocr(self, image: Image.Image) -> List[Dict]:
        arr = np.array(image)
        try:
            results = self.paddle.ocr(arr, cls=True)
            out = []
            for line in results:
                for res in line:
                    txt = res[1][0]
                    conf = float(res[1][1])
                    bbox = res[0]
                    out.append({
                        "text": txt,
                        "confidence": conf,
                        "bbox": {
                            "x": int(bbox[0][0]),
                            "y": int(bbox[0][1]),
                            "width": int(bbox[2][0] - bbox[0][0]),
                            "height": int(bbox[2][1] - bbox[0][1]),
                        }
                    })
            return out
        except Exception as e:
            logger.error(f"PaddleOCR failed: {e}")
            return []

    # --- Public API ---
    def extract_text_from_image(self, image: Union[str, bytes, Image.Image, np.ndarray]) -> Dict[str, Any]:
        with self._resource_manager():
            try:
                # Convert input to PIL
                if isinstance(image, str):
                    img = Image.open(image)
                elif isinstance(image, bytes):
                    img = Image.open(io.BytesIO(image))
                elif isinstance(image, np.ndarray):
                    img = Image.fromarray(image)
                else:
                    img = image

                # Try OCR with multiple engines
                best_ocr_result = None
                best_confidence = 0.0
                
                engines_to_try = ["tesseract", "easyocr", "paddleocr"]
                
                for eng in engines_to_try:
                    try:
                        if self._initialize_engine(eng):
                            # Try both original and preprocessed image
                            for use_preprocessing in [False, True]:
                                test_img = self.preprocess_image(img) if use_preprocessing else img
                                raw = self.ocr_engine(test_img)
                                processed = self._process_ocr_result(raw)
                                
                                text = processed.get("text", "").strip()
                                confidence = processed.get("confidence", 0.0)
                                
                                # Consider this result if it has reasonable text and good confidence
                                if (text and len(text) > 5 and confidence > best_confidence and
                                    confidence > self.confidence_threshold):
                                    best_ocr_result = {
                                        "text": text,
                                        "confidence": confidence,
                                        "engine": eng,
                                        "preprocessed": use_preprocessing
                                    }
                                    best_confidence = confidence
                                    
                    except Exception as e:
                        logger.warning(f"{eng} OCR failed: {e}")
                        continue

                # Always use OCR results if we have any text at all
                if best_ocr_result and best_ocr_result["text"].strip():
                    return {
                        "text": best_ocr_result["text"],
                        "confidence": best_ocr_result["confidence"],
                        "engine": best_ocr_result["engine"],
                        "method": "ocr",
                        "timestamp": time.time(),
                        "memory_mb": psutil.Process().memory_info().rss / 1024 / 1024
                    }
                
                # Try more aggressive OCR preprocessing if initial attempts failed
                logger.info("Initial OCR failed, trying aggressive preprocessing")
                aggressive_result = self._aggressive_ocr_extraction(img)
                if aggressive_result and aggressive_result.strip():
                    return {
                        "text": aggressive_result,
                        "confidence": 0.5,
                        "engine": "tesseract-aggressive",
                        "method": "ocr-aggressive",
                        "timestamp": time.time()
                    }
                
                # Final fallback: return empty or minimal result - NO IMAGE CAPTIONING
                logger.warning("All OCR methods failed to extract text")
                return {
                    "text": "[No text could be extracted from this image]",
                    "confidence": 0.0,
                    "engine": "none",
                    "method": "failed",
                    "timestamp": time.time()
                }

            except Exception as e:
                logger.error(f"OCR pipeline failed: {e}")
                return {
                    "text": "[Critical OCR failure - please check image quality and try again]",
                    "confidence": 0.0,
                    "engine": "none",
                    "error": str(e)
                }

    def _aggressive_ocr_extraction(self, image: Image.Image) -> str:
        """Try aggressive OCR preprocessing techniques for difficult images."""
        if not TESSERACT_AVAILABLE:
            return ""
            
        try:
            import cv2
            # Convert PIL to numpy array
            img_array = np.array(image)
            
            # Try multiple aggressive preprocessing techniques
            techniques = [
                self._preprocess_high_contrast,
                self._preprocess_denoise_sharpen,
                self._preprocess_morphological,
                self._preprocess_threshold_adaptive,
                self._preprocess_scale_up
            ]
            
            best_text = ""
            best_length = 0
            
            for technique in techniques:
                try:
                    processed_img = technique(img_array)
                    pil_img = Image.fromarray(processed_img)
                    
                    # Try different Tesseract configurations
                    configs = [
                        '--psm 6',  # Uniform block of text
                        '--psm 8',  # Single word
                        '--psm 7',  # Single text line
                        '--psm 11', # Sparse text
                        '--psm 13', # Raw line
                        '--psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz .,;:!?()-'
                    ]
                    
                    for config in configs:
                        try:
                            text = pytesseract.image_to_string(pil_img, config=config, lang=self.language).strip()
                            if len(text) > best_length and len(text) > 3:
                                best_text = text
                                best_length = len(text)
                        except:
                            continue
                            
                except Exception as e:
                    logger.debug(f"Aggressive preprocessing technique failed: {e}")
                    continue
            
            return best_text
            
        except Exception as e:
            logger.warning(f"Aggressive OCR extraction failed: {e}")
            return ""
    
    def _preprocess_high_contrast(self, img_array: np.ndarray) -> np.ndarray:
        """High contrast preprocessing."""
        if not OPENCV_AVAILABLE:
            return img_array
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape) == 3 else img_array
        return cv2.convertScaleAbs(gray, alpha=2.0, beta=-50)
    
    def _preprocess_denoise_sharpen(self, img_array: np.ndarray) -> np.ndarray:
        """Denoise and sharpen preprocessing."""
        if not OPENCV_AVAILABLE:
            return img_array
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape) == 3 else img_array
        denoised = cv2.fastNlMeansDenoising(gray)
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        return sharpened
    
    def _preprocess_morphological(self, img_array: np.ndarray) -> np.ndarray:
        """Morphological operations preprocessing."""
        if not OPENCV_AVAILABLE:
            return img_array
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape) == 3 else img_array
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        processed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        return processed
    
    def _preprocess_threshold_adaptive(self, img_array: np.ndarray) -> np.ndarray:
        """Adaptive threshold preprocessing."""
        if not OPENCV_AVAILABLE:
            return img_array
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape) == 3 else img_array
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10)
    
    def _preprocess_scale_up(self, img_array: np.ndarray) -> np.ndarray:
        """Scale up image for better OCR."""
        if not OPENCV_AVAILABLE:
            return img_array
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if len(img_array.shape) == 3 else img_array
        height, width = gray.shape
        scaled = cv2.resize(gray, (width * 3, height * 3), interpolation=cv2.INTER_CUBIC)
        return scaled

    def _process_ocr_result(self, result: Any) -> Dict[str, Any]:
        if not result:
            return {"text": "", "confidence": 0.0}
        if isinstance(result, list) and all(isinstance(r, dict) for r in result):
            texts = [r["text"] for r in result if r.get("text")]
            confs = [r.get("confidence", 0.0) for r in result if "confidence" in r]
            text = " ".join(texts).strip()
            conf = float(np.mean(confs)) if confs else 0.0
            return {"text": text, "confidence": conf, "word_count": len(text.split())}
        if isinstance(result, dict):
            return {"text": result.get("text", ""), "confidence": result.get("confidence", 0.0)}
        if isinstance(result, str):
            return {"text": result.strip(), "confidence": 0.8}
        return {"text": str(result), "confidence": 0.5}

    def extract_plain_text(self, image: Union[str, bytes, Image.Image, np.ndarray]) -> str:
        return self.extract_text_from_image(image).get("text", "").strip()

    def detect_scanned_pdf(self, pdf_path: str) -> bool:
        try:
            import fitz
            doc = fitz.open(pdf_path)
            for page in doc:
                if page.get_text().strip():
                    return False
            return True
        except Exception as e:
            logger.error(f"PDF scan detect failed: {e}")
            return False


def create_ocr_processor(engine="tesseract", **kwargs) -> OCRProcessor:
    return OCRProcessor(engine=engine, **kwargs)


if __name__ == "__main__":
    ocr = create_ocr_processor()
    print("Testing OCRProcessor with tesseract…")
    print("Engine:", ocr.engine)
