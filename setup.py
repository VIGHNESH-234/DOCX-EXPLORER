"""
Setup script for the Multimodal RAG Chat System.
"""

import os
import sys
import subprocess
from pathlib import Path

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    try:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    except:
        pass

def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        sys.exit(1)
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor} detected")

def install_requirements():
    """Install required packages."""
    print("📦 Installing requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
    except subprocess.CalledProcessError:
        print("❌ Failed to install requirements")
        sys.exit(1)

def setup_directories():
    """Create necessary directories."""
    print("📁 Setting up directories...")
    
    directories = [
        "data",
        "data/uploads",
        "data/images", 
        "data/cache",
        "data/logs",
        "data/chroma_db",
        "data/faiss_index",
        "data/samples",
        "data/backups"
    ]
    
    for dir_name in directories:
        Path(dir_name).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directories created")

def setup_environment():
    """Set up environment file."""
    print("⚙️ Setting up environment...")
    
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if not env_file.exists() and env_example.exists():
        # Copy example to .env
        with open(env_example, 'r') as f:
            content = f.read()
        
        with open(env_file, 'w') as f:
            f.write(content)
        
        print("✅ Created .env file from template")
        print("🔑 Please edit .env file and add your API keys")
    else:
        print("ℹ️ Environment file already exists or template not found")

def check_optional_dependencies():
    """Check for optional dependencies."""
    print("🔍 Checking optional dependencies...")
    
    optional_deps = {
        "tesseract": "Tesseract OCR for text extraction from images",
        "ollama": "Local LLM support (run 'ollama serve' to start)"
    }
    
    for dep, description in optional_deps.items():
        try:
            if dep == "tesseract":
                import pytesseract
                # Configure tesseract path before checking
                tesseract_paths = [
                    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                    "tesseract"  # If it's in PATH
                ]
                
                tesseract_found = False
                for path in tesseract_paths:
                    try:
                        if path == "tesseract" or os.path.exists(path):
                            pytesseract.pytesseract.tesseract_cmd = path
                            version = pytesseract.get_tesseract_version()
                            print(f"✅ {dep}: Available (version {version}) at {path}")
                            tesseract_found = True
                            break
                    except Exception:
                        continue
                
                if not tesseract_found:
                    print(f"⚠️ {dep}: Not available - {description}")
            elif dep == "ollama":
                import requests
                response = requests.get("http://localhost:11434/api/tags", timeout=2)
                if response.status_code == 200:
                    print(f"✅ {dep}: Running")
                else:
                    print(f"⚠️ {dep}: Not running - {description}")
        except Exception:
            print(f"⚠️ {dep}: Not available - {description}")

def create_sample_files():
    """Create sample files for testing."""
    print("📄 Creating sample files...")
    
    samples_dir = Path("data/samples")
    
    # Sample text file
    sample_txt = samples_dir / "welcome.txt"
    if not sample_txt.exists():
        with open(sample_txt, 'w') as f:
            f.write("""Welcome to the Multimodal RAG Chat System!

This system allows you to:
- Upload documents (PDF, DOC/DOCX, CSV, TXT, Images)
- Extract text, images, and tables from documents
- Use OCR for scanned documents
- Chat with your document content using AI
- Search across multiple content types

Features:
- Supports multiple file formats
- OCR capabilities with Tesseract and EasyOCR
- Vector search with ChromaDB or FAISS
- Multiple LLM providers (OpenAI, Groq, HuggingFace, Local)
- Beautiful Streamlit interface

Get started by uploading some documents and asking questions!
""")
    
    # Sample CSV
    sample_csv = samples_dir / "sample_data.csv"
    if not sample_csv.exists():
        import pandas as pd
        df = pd.DataFrame({
            'Product': ['Laptop', 'Mouse', 'Keyboard', 'Monitor'],
            'Price': [999.99, 29.99, 79.99, 299.99],
            'Category': ['Electronics', 'Accessories', 'Accessories', 'Electronics'],
            'Stock': [15, 100, 45, 8]
        })
        df.to_csv(sample_csv, index=False)
    
    print("✅ Sample files created")

def main():
    """Main setup function."""
    print("🚀 Setting up Multimodal RAG Chat System...")
    print("=" * 50)
    
    # Check Python version
    check_python_version()
    
    # Install requirements
    install_requirements()
    
    # Setup directories
    setup_directories()
    
    # Setup environment
    setup_environment()
    
    # Check optional dependencies
    check_optional_dependencies()
    
    # Create sample files
    create_sample_files()
    
    print("=" * 50)
    print("🎉 Setup complete!")
    print()
    print("Next steps:")
    print("1. Edit .env file and add your API keys")
    print("2. Install Tesseract OCR (optional): https://github.com/tesseract-ocr/tesseract")
    print("3. Install Ollama for local LLM (optional): https://ollama.ai/")
    print("4. Run the application: streamlit run app.py")
    print()
    print("For help and documentation, see README.md")

if __name__ == "__main__":
    main()
