"""
Debug script to test OCR pipeline and vector storage in multimodal RAG system.
This script will help identify where the text extraction is failing.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tempfile
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from processors.document_processor import DocumentProcessor
from processors.data_extractor.ocr_processor import create_ocr_processor
from storage.vector_store import get_vector_store_manager

def create_test_image_with_text():
    """Create a test image with readable text for OCR testing."""
    # Create a white image
    img = Image.new('RGB', (800, 400), color='white')
    draw = ImageDraw.Draw(img)
    
    # Add text to the image
    text_lines = [
        "This is a test document for OCR processing.",
        "It contains multiple lines of text.",
        "The system should extract this text successfully.",
        "Key information: Project ID 12345",
        "Status: Active, Date: 2024-01-15"
    ]
    
    y_position = 50
    for line in text_lines:
        draw.text((50, y_position), line, fill='black')
        y_position += 40
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
    img.save(temp_file.name)
    return temp_file.name

def test_ocr_extraction():
    """Test OCR text extraction directly."""
    print("=" * 60)
    print("TESTING OCR EXTRACTION")
    print("=" * 60)
    
    # Create test image
    test_image_path = create_test_image_with_text()
    print(f"Created test image: {test_image_path}")
    
    try:
        # Test OCR processor directly
        ocr_processor = create_ocr_processor()
        print(f"OCR Engine: {ocr_processor.engine}")
        
        # Extract text from test image
        result = ocr_processor.extract_text_from_image(test_image_path)
        print(f"OCR Result Type: {type(result)}")
        print(f"OCR Result: {result}")
        
        if isinstance(result, dict):
            extracted_text = result.get('text', '')
            confidence = result.get('confidence', 0)
            print(f"Extracted Text: '{extracted_text}'")
            print(f"Confidence: {confidence}")
            
            if extracted_text.strip():
                print("SUCCESS: OCR extraction successful!")
                return True, extracted_text
            else:
                print("FAIL: OCR extraction failed - no text extracted")
                return False, ""
        else:
            print(f"FAIL: Unexpected OCR result format: {type(result)}")
            return False, ""
            
    except Exception as e:
        print(f"FAIL: OCR extraction error: {e}")
        import traceback
        traceback.print_exc()
        return False, ""
    finally:
        # Clean up
        if os.path.exists(test_image_path):
            os.unlink(test_image_path)

def test_document_processing():
    """Test document processor with image."""
    print("\n" + "=" * 60)
    print("TESTING DOCUMENT PROCESSING")
    print("=" * 60)
    
    # Create test image
    test_image_path = create_test_image_with_text()
    
    try:
        doc_processor = DocumentProcessor()
        
        # Process the image
        df = doc_processor.process_document(
            test_image_path,
            extract_images=True,
            use_ocr=True,
            chunk_text=False
        )
        
        print(f"Processing result type: {type(df)}")
        print(f"DataFrame shape: {df.shape}")
        print(f"DataFrame columns: {list(df.columns)}")
        
        if not df.empty:
            print("SUCCESS: Document processing successful!")
            print("\nDataFrame content:")
            for idx, row in df.iterrows():
                print(f"Row {idx}:")
                print(f"  Source: {row.get('source', 'N/A')}")
                print(f"  Content Type: {row.get('content_type', 'N/A')}")
                print(f"  Content Length: {len(str(row.get('content', '')))}")
                print(f"  Content Preview: {str(row.get('content', ''))[:100]}...")
                print(f"  Token Count: {row.get('token_count', 'N/A')}")
            return True, df
        else:
            print("FAIL: Document processing failed - empty DataFrame")
            return False, pd.DataFrame()
            
    except Exception as e:
        print(f"FAIL: Document processing error: {e}")
        import traceback
        traceback.print_exc()
        return False, pd.DataFrame()
    finally:
        if os.path.exists(test_image_path):
            os.unlink(test_image_path)

def test_vector_storage(df):
    """Test vector storage and retrieval."""
    print("\n" + "=" * 60)
    print("TESTING VECTOR STORAGE")
    print("=" * 60)
    
    try:
        # Get vector store manager
        vector_manager = get_vector_store_manager("debug_test")
        
        # Clear any existing data
        vector_manager.clear_collection()
        
        # Add DataFrame to vector store
        vector_manager.add_dataframe(df)
        print("SUCCESS: Documents added to vector store")
        
        # Get stats
        stats = vector_manager.get_stats()
        print(f"Vector store stats: {stats}")
        
        # Test search
        test_queries = [
            "test document",
            "project ID",
            "status active",
            "OCR processing"
        ]
        
        for query in test_queries:
            print(f"\nTesting search query: '{query}'")
            results = vector_manager.search_mixed(query, k=3)
            
            if results:
                print(f"SUCCESS: Search successful - found {sum(len(v) for v in results.values())} results")
                for content_type, content_results in results.items():
                    if content_results:
                        print(f"  {content_type}: {len(content_results)} results")
                        for i, result in enumerate(content_results[:2]):  # Show first 2
                            print(f"    Result {i+1}: Score={result.get('score', 0):.3f}")
                            print(f"    Content: {result.get('content', '')[:100]}...")
            else:
                print(f"FAIL: No search results for query: '{query}'")
        
        return True
        
    except Exception as e:
        print(f"FAIL: Vector storage error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_pdf_processing():
    """Test PDF processing if available."""
    print("\n" + "=" * 60)
    print("TESTING PDF PROCESSING (if available)")
    print("=" * 60)
    
    try:
        from processors.data_extractor.pdf_content_extractor import process_uploaded_pdf
        print("SUCCESS: PDF processor available")
        
        # Note: This would require an actual PDF file to test
        print("INFO: PDF processing test requires actual PDF file")
        return True
        
    except Exception as e:
        print(f"FAIL: PDF processing error: {e}")
        return False

def main():
    """Run comprehensive OCR pipeline debug test."""
    print("MULTIMODAL RAG OCR PIPELINE DEBUG TEST")
    print("=" * 60)
    
    results = {}
    
    # Test 1: OCR Extraction
    ocr_success, extracted_text = test_ocr_extraction()
    results['ocr'] = ocr_success
    
    # Test 2: Document Processing
    doc_success, df = test_document_processing()
    results['document_processing'] = doc_success
    
    # Test 3: Vector Storage (only if document processing succeeded)
    if doc_success and not df.empty:
        vector_success = test_vector_storage(df)
        results['vector_storage'] = vector_success
    else:
        results['vector_storage'] = False
        print("FAIL: Skipping vector storage test - no processed documents")
    
    # Test 4: PDF Processing
    pdf_success = test_pdf_processing()
    results['pdf_processing'] = pdf_success
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    for test_name, success in results.items():
        status = "PASS" if success else "FAIL"
        print(f"{test_name.replace('_', ' ').title()}: {status}")

    if all(results.values()):
        print("\nSUCCESS: All tests passed! OCR pipeline is working correctly.")
    else:
        print("\nWARNING: Some tests failed. Check the detailed output above for issues.")

        # Provide specific recommendations
        print("\nRECOMMENDATIONS:")

        if not results['ocr']:
            print("- OCR extraction failed. Check Tesseract installation and image quality.")

        if not results['document_processing']:
            print("- Document processing failed. Check field mapping and error handling.")

        
        if not results['vector_storage']:
            print("- Vector storage failed. Check vector database configuration and content field mapping.")

if __name__ == "__main__":
    main()
