#!/usr/bin/env python3
"""
Test script to debug the complete image processing and chat flow.
This will help identify where the OCR text is getting lost in the pipeline.
"""

import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import logging
import tempfile
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_test_statechart():
    """Create a test statechart image with clear text."""
    # Create a larger image for better OCR
    img = Image.new('RGB', (800, 600), color='white')
    draw = ImageDraw.Draw(img)
    
    # Try to use a better font
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    # Draw statechart text clearly
    text_lines = [
        "Payment Successful",
        "Payment Verified", 
        "Customer Cancels Order",
        "Order Confirmed",
        "Start Food Preparation",
        "Restaurant Cancels Order",
        "Order Cancelled",
        "Food Ready for Pickup",
        "Order Terminated",
        "Process Complete"
    ]
    
    y_pos = 50
    for line in text_lines:
        draw.text((50, y_pos), line, fill='black', font=font)
        y_pos += 40
    
    return img

def test_complete_flow():
    """Test the complete flow from image upload to chat query."""
    print("Testing Complete Image Processing and Chat Flow")
    print("=" * 60)
    
    # Step 1: Create test image
    print("\n1. Creating test statechart image...")
    test_img = create_test_statechart()
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
        test_img.save(tmp_file.name)
        test_image_path = tmp_file.name
        print(f"Test image saved: {test_image_path}")
    
    # Step 2: Test OCR extraction
    print("\n2. Testing OCR extraction...")
    try:
        from src.processors.data_extractor.ocr_processor import OCRProcessor
        ocr_processor = OCRProcessor()
        ocr_result = ocr_processor.extract_text_from_image(test_image_path)
        
        print(f"OCR Result:")
        print(f"  Text: '{ocr_result.get('text', '')}'")
        print(f"  Confidence: {ocr_result.get('confidence', 0)}")
        print(f"  Engine: {ocr_result.get('engine', 'unknown')}")
        print(f"  Method: {ocr_result.get('method', 'unknown')}")
        
        if not ocr_result.get('text', '').strip():
            print("OCR failed to extract text!")
            return False
        else:
            print("OCR extraction successful")
            
    except Exception as e:
        print(f"OCR extraction failed: {e}")
        return False
    
    # Step 3: Test document processing
    print("\n3. Testing document processing...")
    try:
        from src.processors.document_processor import DocumentProcessor
        doc_processor = DocumentProcessor()
        
        # Process as bytes (like uploaded file)
        with open(test_image_path, 'rb') as f:
            file_bytes = f.read()
        
        df = doc_processor.process_document(file_bytes, filename="statechart.png", use_ocr=True)
        
        print(f"Document processing result:")
        print(f"  DataFrame shape: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        
        if not df.empty:
            print(f"  Content preview:")
            for idx, row in df.iterrows():
                print(f"    Row {idx}:")
                print(f"      Source: {row.get('source', 'N/A')}")
                print(f"      Content Type: {row.get('content_type', 'N/A')}")
                print(f"      Content: '{str(row.get('content', ''))[:100]}...'")
                print(f"      Token Count: {row.get('token_count', 0)}")
            print("Document processing successful")
        else:
            print("Document processing returned empty DataFrame!")
            return False
            
    except Exception as e:
        print(f"Document processing failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 4: Test vector store addition
    print("\n4. Testing vector store addition...")
    try:
        from src.storage.vector_store import get_vector_store_manager
        vector_manager = get_vector_store_manager()
        
        # Clear existing data
        vector_manager.clear_collection()
        
        # Add the processed document
        vector_manager.add_dataframe(df)
        
        # Check stats
        stats = vector_manager.get_stats()
        print(f"Vector store stats:")
        print(f"  Total documents: {stats.get('total_documents', 0)}")
        print(f"  Collection name: {stats.get('collection_name', 'N/A')}")
        
        if stats.get('total_documents', 0) > 0:
            print("Vector store addition successful")
        else:
            print("No documents added to vector store!")
            return False
            
    except Exception as e:
        print(f"Vector store addition failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 5: Test vector search
    print("\n5. Testing vector search...")
    try:
        # Test various search queries
        test_queries = [
            "statechart.png",
            "statechart",
            "payment",
            "order",
            "food preparation",
            "process complete"
        ]
        
        for query in test_queries:
            print(f"\n  Searching for: '{query}'")
            
            # Test different search methods
            results = vector_manager.store.search(query, k=3)
            print(f"    Direct search results: {len(results)}")
            
            for i, result in enumerate(results):
                print(f"      Result {i+1}:")
                print(f"        Score: {result.get('score', 0):.3f}")
                print(f"        Source: {result['metadata'].get('source', 'N/A')}")
                print(f"        Content Type: {result['metadata'].get('content_type', 'N/A')}")
                print(f"        Content: '{result.get('content', '')[:50]}...'")
            
            # Test mixed search
            mixed_results = vector_manager.search_mixed(query, k=3)
            print(f"    Mixed search results: {sum(len(v) for v in mixed_results.values())}")
            for content_type, type_results in mixed_results.items():
                if type_results:
                    print(f"      {content_type}: {len(type_results)} results")
        
        print("Vector search testing completed")
        
    except Exception as e:
        print(f"Vector search failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 6: Test chat response generation
    print("\n6. Testing chat response generation...")
    try:
        from src.integrations.llm_integration import get_chat_manager
        chat_manager = get_chat_manager()
        
        # Test query about the statechart
        query = "summarize statechart.png"
        print(f"Chat query: '{query}'")
        
        # Get search results
        search_results = vector_manager.search_mixed(query, k=5)
        
        # Prepare context (similar to UI app)
        context_parts = []
        for content_type, results in search_results.items():
            if results:
                context_parts.append(f"\n--- {content_type.upper()} CONTENT ---")
                for result in results[:2]:  # Top 2 per type
                    context_parts.append(f"Source: {result['metadata'].get('source', 'Unknown')}")
                    context_parts.append(f"Content: {result['content'][:500]}...")
                    context_parts.append("")
        
        context = "\n".join(context_parts)
        print(f"Context prepared (length: {len(context)} chars)")
        print(f"Context preview: {context[:200]}...")
        
        # Generate response
        response = chat_manager.generate_response(query, context=context)
        print(f"\nChat response:")
        print(f"'{response}'")
        
        # Check if response uses OCR content
        ocr_text = ocr_result.get('text', '').lower()
        response_lower = response.lower()
        
        # Look for key terms from OCR text in response
        ocr_terms = ['payment', 'order', 'food', 'preparation', 'cancelled', 'complete']
        found_terms = [term for term in ocr_terms if term in ocr_text and term in response_lower]
        
        print(f"\nOCR terms found in response: {found_terms}")
        
        if found_terms or 'statechart' in response_lower:
            print("Chat response appears to use OCR content")
        else:
            print("Chat response does not appear to use OCR content")
            print(f"OCR text: '{ocr_text}'")
            
    except Exception as e:
        print(f"Chat response generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 60)
    print("Complete flow test finished!")
    
    # Cleanup
    Path(test_image_path).unlink(missing_ok=True)
    
    return True

if __name__ == "__main__":
    success = test_complete_flow()
    if success:
        print("All tests passed!")
    else:
        print("Some tests failed!")
