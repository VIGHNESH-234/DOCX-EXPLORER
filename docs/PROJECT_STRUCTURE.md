# 📁 Project Structure - Multimodal RAG Chat System

The project has been reorganized into a clear, modular structure that separates concerns and makes it easy to understand what each component does.

## 🗂️ Directory Structure

```
Major_PR/
├── 📱 main.py                          # Main entry point with CLI commands
├── 🚀 setup.py                         # System setup and installation
├── 📋 requirements.txt                 # Python dependencies
│
├── 📂 src/                             # Source code (organized by function)
│   ├── 🧠 core/                        # Core functionality
│   │   ├── config.py                   # Configuration and settings
│   │   ├── utils.py                    # Utility functions
│   │   └── __init__.py                 # Core module exports
│   │
│   ├── 📄 processors/                  # Document processing
│   │   ├── document_processor.py       # Multi-format document processor
│   │   ├── data_extractor/             # Existing PDF extraction modules
│   │   │   ├── pdf_content_extractor.py
│   │   │   ├── ocr_processor.py
│   │   │   └── context_reduction.py
│   │   ├── data_summarization/         # Content summarization
│   │   │   └── context_summarization.py
│   │   └── __init__.py                 # Processor module exports
│   │
│   ├── 🔍 storage/                     # Vector storage and retrieval
│   │   ├── vector_store.py             # ChromaDB/FAISS vector storage
│   │   └── __init__.py                 # Storage module exports
│   │
│   ├── 💬 ui/                          # User interface
│   │   ├── app.py                      # Main Streamlit application
│   │   └── __init__.py                 # UI module exports
│   │
│   ├── 🔌 integrations/                # External integrations
│   │   ├── llm_integration.py          # LLM provider integrations
│   │   └── __init__.py                 # Integration module exports
│   │
│   └── __init__.py                     # Main source package
│
├── 🧪 tests/                           # Testing
│   └── test_system.py                  # System integration tests
│
├── 📚 docs/                            # Documentation
│   ├── README.md                       # Main documentation
│   └── PROJECT_STRUCTURE.md            # This file
│
└── ⚙️ config/                          # Configuration files
    ├── .env.example                    # Environment template
    └── .streamlit/                     # Streamlit configuration
        └── config.toml
```

## 🎯 Module Purposes

### 🧠 Core (`src/core/`)
**Purpose**: Shared functionality and configuration
- `config.py`: Application settings, API keys, model configurations
- `utils.py`: Utility functions, logging, validation, file operations

### 📄 Processors (`src/processors/`)
**Purpose**: Document processing and content extraction
- `document_processor.py`: Main processor supporting multiple file formats
- `data_extractor/`: Existing PDF processing modules (enhanced)
- `data_summarization/`: Content summarization capabilities

### 🔍 Storage (`src/storage/`)
**Purpose**: Vector storage and similarity search
- `vector_store.py`: Unified interface for ChromaDB and FAISS

### 💬 UI (`src/ui/`)
**Purpose**: User interface and interaction
- `app.py`: Main Streamlit application with chat interface

### 🔌 Integrations (`src/integrations/`)
**Purpose**: External API and service integrations
- `llm_integration.py`: Multiple LLM provider support with fallbacks

## 🚀 Usage Commands

The new structure provides a simple command-line interface:

```bash
# Start the application
python main.py app

# Run system tests
python main.py test

# Run initial setup
python main.py setup

# Show help
python main.py help
```

## 📦 Import Structure

The reorganized modules use relative imports for better organization:

```python
# Core modules
from src.core import settings, validate_api_keys
from src.core.utils import setup_logging

# Processors
from src.processors import DocumentProcessor
from src.processors.document_processor import process_uploaded_file

# Storage
from src.storage import get_vector_store_manager

# Integrations
from src.integrations import get_chat_manager

# UI (run directly)
# streamlit run src/ui/app.py
```

## 🔄 Migration from Old Structure

The reorganization maintains backward compatibility while improving clarity:

**Old Structure** → **New Structure**
- `config.py` → `src/core/config.py`
- `utils.py` → `src/core/utils.py`
- `document_processor.py` → `src/processors/document_processor.py`
- `vector_store.py` → `src/storage/vector_store.py`
- `app.py` → `src/ui/app.py`
- `llm_integration.py` → `src/integrations/llm_integration.py`
- `test_system.py` → `tests/test_system.py`
- `README.md` → `docs/README.md`

## 🎨 Benefits of New Structure

1. **Clear Separation of Concerns**: Each directory has a specific purpose
2. **Easy Navigation**: Find components quickly by their function
3. **Modular Design**: Components can be developed and tested independently
4. **Scalability**: Easy to add new processors, storage backends, or integrations
5. **Professional Structure**: Follows Python packaging best practices
6. **Better Testing**: Isolated modules are easier to test
7. **Documentation**: Clear structure makes documentation more effective

## 🔧 Development Workflow

1. **Configuration**: Edit `src/core/config.py` for settings
2. **Add Processors**: Extend `src/processors/` for new document types
3. **Add Storage**: Extend `src/storage/` for new vector stores
4. **Add Integrations**: Extend `src/integrations/` for new LLM providers
5. **UI Changes**: Modify `src/ui/app.py` for interface updates
6. **Testing**: Add tests to `tests/` directory
7. **Documentation**: Update `docs/` for new features

This structure makes the codebase more maintainable, understandable, and professional while preserving all existing functionality.
