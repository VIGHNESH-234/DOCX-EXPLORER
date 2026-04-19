#!/usr/bin/env python3
"""
Test script to verify PDF processing works correctly after parameter fixes.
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

def create_test_pdf():
    """Create a simple test PDF with text and basic content."""
    try:
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import letter
        
        # Create temporary PDF file
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_file:
            pdf_path = tmp_file.name
        
        # Create PDF with text content
        c = canvas.Canvas(pdf_path, pagesize=letter)
        
        # Add text content
        c.drawString(100, 750, "Test Financial Document")
        c.drawString(100, 720, "Company: Test Corp")
        c.drawString(100, 690, "Revenue: $1,000,000")
        c.drawString(100, 660, "Expenses: $800,000")
        c.drawString(100, 630, "Net Income: $200,000")
        c.drawString(100, 600, "Assets: $5,000,000")
        c.drawString(100, 570, "Liabilities: $3,000,000")
        c.drawString(100, 540, "Equity: $2,000,000")
        
        # Add more content on page 2
        c.showPage()
        c.drawString(100, 750, "Financial Analysis")
        c.drawString(100, 720, "Profit Margin: 20%")
        c.drawString(100, 690, "ROI: 10%")
        c.drawString(100, 660, "Debt to Equity: 1.5")
        
        c.save()
        return pdf_path
        
    except ImportError:
        logger.warning("reportlab not available, using existing PDF if available")
        return None

def test_pdf_processing():
    """Test PDF processing with the fixed parameters."""
    print("Testing PDF Processing")
    print("=" * 40)
    
    # Step 1: Create or use test PDF
    print("\n1. Preparing test PDF...")
    test_pdf_path = create_test_pdf()
    
    if not test_pdf_path:
        # Look for existing PDF in project
        pdf_files = list(Path(".").glob("*.pdf"))
        if pdf_files:
            test_pdf_path = str(pdf_files[0])
            print(f"Using existing PDF: {test_pdf_path}")
        else:
            print("No PDF available for testing")
            return False
    else:
        print(f"Created test PDF: {test_pdf_path}")
    
    # Step 2: Test document processor
    print("\n2. Testing document processor...")
    try:
        from src.processors.document_processor import DocumentProcessor
        doc_processor = DocumentProcessor()
        
        # Process PDF with bytes (like uploaded file)
        with open(test_pdf_path, 'rb') as f:
            file_bytes = f.read()
        
        df = doc_processor.process_document(
            file_bytes, 
            filename="test-financials.pdf",
            extract_images=True,
            use_ocr=True,
            chunk_text=True
        )
        
        print(f"Document processing result:")
        print(f"  DataFrame shape: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        
        if not df.empty:
            print(f"  Content types found:")
            content_types = df['content_type'].value_counts()
            for content_type, count in content_types.items():
                print(f"    {content_type}: {count} items")
            
            print(f"  Sample content:")
            for idx, row in df.head(3).iterrows():
                print(f"    Row {idx}:")
                print(f"      Source: {row.get('source', 'N/A')}")
                print(f"      Page: {row.get('page', 'N/A')}")
                print(f"      Type: {row.get('content_type', 'N/A')}")
                print(f"      Content: '{str(row.get('content', ''))[:80]}...'")
                print(f"      Tokens: {row.get('token_count', 0)}")
            
            print("Document processing successful")
        else:
            print("Document processing returned empty DataFrame!")
            return False
            
    except Exception as e:
        print(f"Document processing failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 3: Test vector store integration
    print("\n3. Testing vector store integration...")
    try:
        from src.storage.vector_store import get_vector_store_manager
        vector_manager = get_vector_store_manager()
        
        # Clear and add documents
        vector_manager.clear_collection()
        vector_manager.add_dataframe(df)
        
        # Check stats
        stats = vector_manager.get_stats()
        print(f"Vector store stats:")
        print(f"  Total documents: {stats.get('total_documents', 0)}")
        print(f"  Collection: {stats.get('collection_name', 'N/A')}")
        
        if stats.get('total_documents', 0) > 0:
            print("Vector store integration successful")
        else:
            print("No documents added to vector store!")
            return False
            
    except Exception as e:
        print(f"Vector store integration failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 4: Test search and retrieval
    print("\n4. Testing search and retrieval...")
    try:
        # Test financial queries
        test_queries = [
            "revenue",
            "financial analysis", 
            "profit margin",
            "assets and liabilities",
            "company financials"
        ]
        
        for query in test_queries:
            print(f"\n  Searching for: '{query}'")
            
            # Test mixed search
            results = vector_manager.search_mixed(query, k=3)
            total_results = sum(len(v) for v in results.values())
            print(f"    Total results: {total_results}")
            
            for content_type, type_results in results.items():
                if type_results:
                    print(f"      {content_type}: {len(type_results)} results")
                    for i, result in enumerate(type_results[:2]):  # Show top 2
                        print(f"        Result {i+1}: Score {result.get('score', 0):.3f}")
                        print(f"          Content: '{result.get('content', '')[:60]}...'")
        
        print("Search and retrieval testing completed")
        
    except Exception as e:
        print(f"Search testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 5: Test chat response
    print("\n5. Testing chat response...")
    try:
        from src.integrations.llm_integration import get_chat_manager
        chat_manager = get_chat_manager()
        
        # Test financial query
        query = "What are the key financial metrics in this document?"
        print(f"Chat query: '{query}'")
        
        # Get context from search
        search_results = vector_manager.search_mixed(query, k=5)
        
        # Prepare context
        context_parts = []
        for content_type, results in search_results.items():
            if results:
                context_parts.append(f"\n--- {content_type.upper()} CONTENT ---")
                for result in results[:2]:
                    context_parts.append(f"Source: {result['metadata'].get('source', 'Unknown')}")
                    context_parts.append(f"Content: {result['content'][:300]}...")
                    context_parts.append("")
        
        context = "\n".join(context_parts)
        print(f"Context prepared (length: {len(context)} chars)")
        
        # Generate response
        response = chat_manager.generate_response(query, context=context)
        print(f"\nChat response:")
        print(f"'{response}'")
        
        # Check if response uses financial content
        financial_terms = ['revenue', 'profit', 'assets', 'liabilities', 'financial']
        response_lower = response.lower()
        found_terms = [term for term in financial_terms if term in response_lower]
        
        print(f"\nFinancial terms found in response: {found_terms}")
        
        if found_terms:
            print("Chat response uses PDF financial content")
        else:
            print("Chat response may not be using PDF content properly")
            
    except Exception as e:
        print(f"Chat response testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 40)
    print("PDF processing test completed!")
    
    # Cleanup
    if test_pdf_path and test_pdf_path.startswith('/tmp'):
        Path(test_pdf_path).unlink(missing_ok=True)
    
    return True

if __name__ == "__main__":
    success = test_pdf_processing()
    if success:
        print("All PDF processing tests passed!")
    else:
        print("Some PDF processing tests failed!")
