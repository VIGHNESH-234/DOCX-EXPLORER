"""
Test script for pure OCR text extraction without image captioning fallbacks.
"""

import sys
from pathlib import Path
import tempfile
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from processors.data_extractor.ocr_processor import create_ocr_processor
from processors.document_processor import DocumentProcessor
from PIL import Image, ImageDraw, ImageFont

def test_ocr_with_existing_image():
    """Test OCR with an existing image from the project."""
    # Find an image to test with
    image_paths = [
        "data/images/MAJOR PROJECT REPORT/img00007_p1.png",
        "data/images/MAJOR PROJECT REPORT/img00030_p10.png",
        "data/images/Module2.pptx/img00074_p12.png"
    ]
    
    ocr_processor = create_ocr_processor()
    
    for img_path in image_paths:
        full_path = Path(__file__).parent / img_path
        if full_path.exists():
            print(f"\n{'='*60}")
            print(f"TESTING OCR WITH: {img_path}")
            print(f"{'='*60}")
            
            try:
                result = ocr_processor.extract_text_from_image(str(full_path))
                print(f"OCR Method: {result.get('method', 'unknown')}")
                print(f"OCR Engine: {result.get('engine', 'unknown')}")
                print(f"Confidence: {result.get('confidence', 0)}")
                print(f"Text Length: {len(result.get('text', ''))}")
                print(f"Extracted Text:")
                print("-" * 40)
                print(result.get('text', '[No text]'))
                print("-" * 40)
                
                if result.get('method') == 'ocr' or result.get('method') == 'ocr-aggressive':
                    print("SUCCESS: Pure OCR extraction worked!")
                else:
                    print("FAILED: Fell back to non-OCR method")
                    
            except Exception as e:
                print(f"❌ ERROR: {e}")
                import traceback
                traceback.print_exc()
            
            break  # Test with first available image
    else:
        print("No test images found")

def test_document_processor_ocr():
    """Test document processor with pure OCR."""
    print(f"\n{'='*60}")
    print("TESTING DOCUMENT PROCESSOR WITH PURE OCR")
    print(f"{'='*60}")
    
    # Find an image to test with
    image_paths = [
        "data/images/MAJOR PROJECT REPORT/img00007_p1.png",
        "data/images/MAJOR PROJECT REPORT/img00030_p10.png",
        "data/images/Module2.pptx/img00074_p12.png"
    ]
    
    doc_processor = DocumentProcessor()
    
    for img_path in image_paths:
        full_path = Path(__file__).parent / img_path
        if full_path.exists():
            try:
                df = doc_processor.process_document(
                    str(full_path),
                    extract_images=True,
                    use_ocr=True,
                    chunk_text=False
                )
                
                if not df.empty:
                    row = df.iloc[0]
                    content = row.get('content', '')
                    metadata = row.get('metadata', {})
                    
                    print(f"Content Type: {row.get('content_type', 'unknown')}")
                    print(f"OCR Method: {metadata.get('ocr_method', 'unknown')}")
                    print(f"OCR Confidence: {metadata.get('ocr_confidence', 0)}")
                    print(f"Text Extraction Successful: {metadata.get('text_extraction_successful', False)}")
                    print(f"Content Length: {len(content)}")
                    print("Content Preview:")
                    print("-" * 40)
                    print(content[:500] + "..." if len(content) > 500 else content)
                    print("-" * 40)
                    
                    if metadata.get('ocr_method') in ['ocr', 'ocr-aggressive']:
                        print("SUCCESS: Document processor using pure OCR!")
                    else:
                        print("FAILED: Document processor not using pure OCR")
                else:
                    print("FAILED: Empty DataFrame returned")
                    
            except Exception as e:
                print(f"❌ ERROR: {e}")
                import traceback
                traceback.print_exc()
            
            break
    else:
        print("No test images found")

def create_test_image_with_clear_text():
    """Create a test image with very clear text."""
    print(f"\n{'='*60}")
    print("TESTING WITH SYNTHETIC CLEAR TEXT IMAGE")
    print(f"{'='*60}")
    
    # Create a high-quality image with clear text
    img = Image.new('RGB', (800, 600), color='white')
    draw = ImageDraw.Draw(img)
    
    # Use default font (larger size)
    try:
        # Try to use a better font if available
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    # Add clear, readable text
    text_lines = [
        "STATECHART DIAGRAM",
        "System Flow Process",
        "",
        "1. User Upload Document",
        "2. Document Type Detection", 
        "3. Text Extraction Process",
        "4. OCR Processing",
        "5. Vector Storage",
        "6. Query Processing",
        "7. Response Generation",
        "",
        "Status: Active",
        "Project ID: 12345",
        "Date: 2024-01-15"
    ]
    
    y_position = 50
    for line in text_lines:
        if line.strip():  # Skip empty lines for positioning
            draw.text((50, y_position), line, fill='black', font=font)
        y_position += 35
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    img.save(temp_file.name)
    
    try:
        ocr_processor = create_ocr_processor()
        result = ocr_processor.extract_text_from_image(temp_file.name)
        
        print(f"OCR Method: {result.get('method', 'unknown')}")
        print(f"OCR Engine: {result.get('engine', 'unknown')}")
        print(f"Confidence: {result.get('confidence', 0)}")
        print(f"Text Length: {len(result.get('text', ''))}")
        print("Extracted Text:")
        print("-" * 40)
        print(result.get('text', '[No text]'))
        print("-" * 40)
        
        if result.get('method') in ['ocr', 'ocr-aggressive']:
            print("SUCCESS: Pure OCR extraction worked with synthetic image!")
        else:
            print("FAILED: OCR failed even with clear synthetic image")
            
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up
        if os.path.exists(temp_file.name):
            try:
                os.unlink(temp_file.name)
            except:
                pass

def main():
    """Run all OCR tests."""
    print("PURE OCR TEXT EXTRACTION TEST")
    print("=" * 60)
    print("Testing OCR without image captioning fallbacks")
    
    # Test 1: Existing project images
    test_ocr_with_existing_image()
    
    # Test 2: Document processor
    test_document_processor_ocr()
    
    # Test 3: Synthetic clear text
    create_test_image_with_clear_text()
    
    print(f"\n{'='*60}")
    print("PURE OCR TESTING COMPLETE")
    print("=" * 60)
    print("If OCR method shows 'ocr' or 'ocr-aggressive', then pure OCR is working!")
    print("If it shows 'caption' or 'hybrid', then there's still a fallback issue.")

if __name__ == "__main__":
    main()
