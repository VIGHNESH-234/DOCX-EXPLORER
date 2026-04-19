"""
Test script for the Multimodal RAG Chat System.
Run this to verify all components are working correctly.
"""

import os
import sys
import logging
import traceback
from pathlib import Path
import pandas as pd

# Add src directory to path
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

def test_imports():
    """Test if all required modules can be imported."""
    print("🧪 Testing imports...")
    
    try:
        from src.core.config import settings, validate_api_keys
        print("✅ Config module imported")
        
        from src.processors.document_processor import DocumentProcessor
        print("✅ Document processor imported")
        
        from src.storage.vector_store import get_vector_store_manager
        print("✅ Vector store imported")
        
        from src.integrations.llm_integration import get_chat_manager
        print("✅ LLM integration imported")
        
        from src.core.utils import validate_environment
        print("✅ Utils imported")
        
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_environment():
    """Test environment setup."""
    print("\n🌍 Testing environment...")
    
    try:
        from src.core.utils import validate_environment
        issues = validate_environment()
        
        if issues:
            print("⚠️ Environment issues found:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("✅ Environment validation passed")
        
        return len(issues) == 0
    except Exception as e:
        print(f"❌ Environment test error: {e}")
        return False

def test_api_keys():
    """Test API key configuration."""
    print("\n🔑 Testing API keys...")
    
    try:
        from src.core.config import validate_api_keys
        api_status = validate_api_keys()
        
        available_apis = []
        for service, available in api_status.items():
            if available:
                available_apis.append(service)
                print(f"✅ {service.title()}: Available")
            else:
                print(f"⚠️ {service.title()}: Not configured")
        
        if available_apis:
            print(f"✅ {len(available_apis)} API(s) configured: {', '.join(available_apis)}")
            return True
        else:
            print("⚠️ No APIs configured - system will use fallback options")
            return False
    except Exception as e:
        print(f"❌ API key test error: {e}")
        return False

def test_document_processing():
    """Test document processing capabilities."""
    print("\n📄 Testing document processing...")
    
    try:
        from src.processors.document_processor import DocumentProcessor
        from src.core.utils import create_sample_documents
        
        # Create sample documents
        samples_dir = create_sample_documents()
        
        # Initialize processor
        processor = DocumentProcessor()
        
        # Test with sample text file
        sample_file = samples_dir / "welcome.txt"
        if sample_file.exists():
            df = processor.process_document(sample_file)
            if not df.empty:
                print(f"✅ Processed sample text file: {len(df)} chunks")
            else:
                print("⚠️ No content extracted from sample file")
        
        # Test supported file types
        supported = processor.supported_extensions
        print(f"✅ Supports {len(supported)} file extensions: {', '.join(list(supported)[:5])}...")
        
        return True
    except Exception as e:
        print(f"❌ Document processing test error: {e}")
        traceback.print_exc()
        return False

def test_vector_store():
    """Test vector store functionality."""
    print("\n🔍 Testing vector store...")
    
    try:
        from src.storage.vector_store import get_vector_store_manager
        
        # Initialize vector store
        vector_manager = get_vector_store_manager("test_collection")
        
        # Test with sample data
        sample_data = pd.DataFrame([
            {
                'source': 'test.txt',
                'page': 1,
                'content_type': 'text',
                'content': 'This is a test document for the RAG system.',
                'token_count': 10,
                'metadata': {'test': True}
            }
        ])
        
        # Add to vector store
        vector_manager.add_dataframe(sample_data)
        
        # Test search
        results = vector_manager.store.search("test document", k=1)
        if results:
            print(f"✅ Vector search working: found {len(results)} results")
        else:
            print("⚠️ Vector search returned no results")
        
        # Get stats
        stats = vector_manager.get_stats()
        print(f"✅ Vector store stats: {stats.get('total_documents', 0)} documents")
        
        # Clean up
        vector_manager.clear_collection()
        
        return True
    except Exception as e:
        print(f"❌ Vector store test error: {e}")
        traceback.print_exc()
        return False

def test_llm_integration():
    """Test LLM integration."""
    print("\n🧠 Testing LLM integration...")
    
    try:
        from src.integrations.llm_integration import get_chat_manager, ChatMessage
        
        # Initialize chat manager
        chat_manager = get_chat_manager()
        
        # Check available models
        available_models = chat_manager.get_available_models()
        if available_models:
            print(f"✅ Available models: {available_models}")
            
            # Test simple response generation
            try:
                response = chat_manager.generate_response(
                    "Hello, this is a test message.",
                    context="Test context for RAG system."
                )
                if response and len(response) > 10:
                    print("✅ LLM response generation working")
                else:
                    print("⚠️ LLM response seems too short or empty")
            except Exception as e:
                print(f"⚠️ LLM response generation failed: {e}")
        else:
            print("⚠️ No LLM models available")
        
        return len(available_models) > 0
    except Exception as e:
        print(f"❌ LLM integration test error: {e}")
        traceback.print_exc()
        return False

def test_optional_dependencies():
    """Test optional dependencies."""
    print("\n🔧 Testing optional dependencies...")
    
    # Test OCR
    try:
        from src.processors.data_extractor.ocr_processor import OCRProcessor
        ocr = OCRProcessor()
        print("✅ OCR processor available")
    except Exception as e:
        print(f"⚠️ OCR processor issue: {e}")
    
    # Test Tesseract
    try:
        import pytesseract
        version = pytesseract.get_tesseract_version()
        print(f"✅ Tesseract OCR available: {version}")
    except Exception as e:
        print(f"⚠️ Tesseract OCR not available: {e}")
    
    # Test EasyOCR
    try:
        import easyocr
        print("✅ EasyOCR available")
    except Exception as e:
        print(f"⚠️ EasyOCR not available: {e}")
    
    # Test local LLM (Ollama)
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            print("✅ Ollama local LLM service running")
        else:
            print("⚠️ Ollama not running")
    except Exception:
        print("⚠️ Ollama not available")

def main():
    """Run all tests."""
    print("🚀 Multimodal RAG Chat System - Test Suite")
    print("=" * 50)
    
    tests = [
        ("Imports", test_imports),
        ("Environment", test_environment),
        ("API Keys", test_api_keys),
        ("Document Processing", test_document_processing),
        ("Vector Store", test_vector_store),
        ("LLM Integration", test_llm_integration)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} test failed with exception: {e}")
            results[test_name] = False
    
    # Test optional dependencies (informational only)
    test_optional_dependencies()
    
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    
    passed = 0
    total = len(tests)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All core tests passed! System is ready to use.")
        print("\nTo start the application, run:")
        print("  streamlit run app.py")
    else:
        print("⚠️ Some tests failed. Please check the issues above.")
        print("\nCommon solutions:")
        print("- Install missing dependencies: pip install -r requirements.txt")
        print("- Configure API keys in .env file")
        print("- Install Tesseract OCR for better document processing")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
