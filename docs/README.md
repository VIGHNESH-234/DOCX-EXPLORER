# 🤖 Multimodal RAG Chat System

A comprehensive, production-ready multimodal Retrieval-Augmented Generation (RAG) chat system built with Streamlit. This system allows you to upload various document types, extract multimodal content, and chat with your documents using AI.

## ✨ Features

### 📄 Document Processing
- **Multiple File Formats**: PDF, DOC/DOCX, CSV, TXT, and Images (JPG, PNG, TIFF, BMP, GIF)
- **OCR Capabilities**: Extract text from scanned documents using Tesseract or EasyOCR
- **Multimodal Content Extraction**: 
  - Text content with formatting preservation
  - Tables with structured data conversion
  - Images with AI-generated descriptions
  - Metadata linking content to source pages

### 🔍 Vector Storage & Retrieval
- **Dual Vector Store Support**: ChromaDB and FAISS
- **Hybrid Search**: Search across text, images, and tables
- **Content Type Filtering**: Filter responses by content type
- **Semantic Search**: Advanced embedding-based similarity search

### 🧠 AI Integration
- **Multiple LLM Providers**: 
  - OpenAI (GPT-3.5, GPT-4)
  - Groq (Llama2, Mixtral)
  - Hugging Face Inference API
  - Local LLMs via Ollama
- **Automatic Fallback**: Seamless switching between providers
- **Free Tier Support**: Optimized for free and freemium APIs

### 💬 Chat Interface
- **Streamlit-based UI**: Beautiful, responsive interface
- **Session Management**: Persistent chat history
- **Progress Indicators**: Real-time processing feedback
- **Source Attribution**: View document sources for responses
- **Content Filtering**: Choose response types (text, images, tables, mixed)

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- At least 2GB RAM
- 1GB free disk space

### Installation

1. **Clone or download the project**
   ```bash
   cd Major_PR
   ```

2. **Run the setup script**
   ```bash
   python setup.py
   ```

3. **Configure API keys** (edit `.env` file)
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   GROQ_API_KEY=your_groq_api_key_here
   HUGGINGFACE_API_KEY=your_huggingface_api_key_here
   ```

4. **Start the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** to `http://localhost:8501`

## 🔧 Configuration

### API Keys (Free Options Available)

#### OpenAI (Recommended)
- Sign up at [OpenAI](https://platform.openai.com/)
- Get $5 free credits for new accounts
- Best performance for chat responses

#### Groq (Fast & Free)
- Sign up at [Groq](https://console.groq.com/)
- Free tier with high rate limits
- Very fast inference

#### Hugging Face (Free)
- Sign up at [Hugging Face](https://huggingface.co/)
- Completely free Inference API
- Good for experimentation

#### Local LLMs (Free)
- Install [Ollama](https://ollama.ai/)
- Run `ollama pull llama2` to download models
- No API keys required

### Optional Dependencies

#### Tesseract OCR (Recommended for scanned documents)
- **Windows**: Download from [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)
- **macOS**: `brew install tesseract`
- **Linux**: `sudo apt-get install tesseract-ocr`

#### EasyOCR (Alternative OCR)
- Automatically installed with requirements
- No additional setup required

## 📁 Project Structure

```
Major_PR/
├── app.py                          # Main Streamlit application
├── config.py                       # Configuration settings
├── document_processor.py           # Multi-format document processing
├── vector_store.py                 # Vector storage management
├── llm_integration.py              # LLM provider integration
├── utils.py                        # Utility functions
├── setup.py                        # Setup script
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment template
├── data_extractor/                 # Existing extraction modules
│   ├── pdf_content_extractor.py   # PDF processing
│   ├── ocr_processor.py            # OCR capabilities
│   └── context_reduction.py       # Text processing
├── data_summarization/             # Content summarization
│   └── context_summarization.py   # Text/image summarization
└── data/                          # Data storage
    ├── uploads/                   # Uploaded files
    ├── images/                    # Extracted images
    ├── cache/                     # Processing cache
    ├── logs/                      # Application logs
    ├── chroma_db/                 # ChromaDB storage
    ├── faiss_index/               # FAISS index files
    └── samples/                   # Sample documents
```

## 🎯 Usage Examples

### 1. Upload and Process Documents

1. **Navigate to "Upload Documents" tab**
2. **Select files** (PDF, DOC, CSV, TXT, Images)
3. **Configure options**:
   - ✅ Extract Images
   - ✅ Use OCR
   - ✅ Chunk Large Text
4. **Click "Process Documents"**

### 2. Chat with Your Documents

1. **Switch to "Chat" tab**
2. **Select content filter**:
   - **Mixed**: All content types
   - **Text**: Text-only responses
   - **Image**: Image-based responses
   - **Table**: Table/data responses
3. **Ask questions**:
   - "What is this document about?"
   - "Show me any tables or data"
   - "Describe the images in the document"
   - "Summarize the key points"

### 3. Example Queries

#### General Questions
- "What are the main topics covered?"
- "Can you summarize this document?"
- "What conclusions does the author draw?"

#### Image-Specific Questions
- "What images are in this document?"
- "Describe the charts and graphs"
- "What does the diagram show?"

#### Table/Data Questions
- "What data is available?"
- "Show me the statistics"
- "What are the key metrics?"

## ⚙️ Advanced Configuration

### Vector Store Selection

Edit `.env` file:
```env
# Use ChromaDB (recommended)
VECTOR_STORE_TYPE=chroma

# Or use FAISS
VECTOR_STORE_TYPE=faiss
```

### Processing Limits

```env
MAX_FILE_SIZE_MB=100
MAX_TOKENS_PER_CHUNK=4000
MAX_IMAGES_PER_PDF=1000
MAX_MEMORY_USAGE_GB=2.0
```

### Model Selection

```env
DEFAULT_LLM_MODEL=gpt-3.5-turbo
DEFAULT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
DEFAULT_OCR_ENGINE=tesseract
```

## 🔧 Troubleshooting

### Common Issues

#### "No API keys configured"
- Edit `.env` file and add at least one API key
- Or install Ollama for local LLM support

#### "Tesseract not found"
- Install Tesseract OCR for your operating system
- Or disable OCR in processing options

#### "ChromaDB/FAISS errors"
- Check disk space (need at least 1GB free)
- Try switching vector store type in `.env`

#### "Memory errors"
- Reduce `MAX_MEMORY_USAGE_GB` in `.env`
- Process smaller files or fewer files at once

#### "Slow processing"
- Enable GPU if available
- Reduce image extraction for large PDFs
- Use smaller embedding models

### Performance Tips

1. **Use GPU acceleration** if available (CUDA)
2. **Process files in batches** rather than all at once
3. **Use local LLMs** for faster responses (Ollama)
4. **Adjust chunk sizes** based on your use case
5. **Clear cache periodically** using the sidebar button

## 🏗️ Architecture

### Core Components

1. **Document Processor** (`document_processor.py`)
   - Handles multiple file formats
   - Extracts text, images, and tables
   - Manages OCR processing

2. **Vector Store Manager** (`vector_store.py`)
   - Manages ChromaDB/FAISS storage
   - Handles embedding generation
   - Provides hybrid search capabilities

3. **LLM Integration** (`llm_integration.py`)
   - Supports multiple providers
   - Automatic fallback handling
   - Context-aware responses

4. **Streamlit App** (`app.py`)
   - User interface
   - Session management
   - Progress tracking

### Data Flow

```
Document Upload → Processing → Content Extraction → Embedding Generation → Vector Storage → Query Processing → LLM Response → User Interface
```

## 🤝 Contributing

### Development Setup

1. **Clone the repository**
2. **Install development dependencies**
   ```bash
   pip install -r requirements.txt
   pip install black flake8 pytest
   ```
3. **Run tests**
   ```bash
   pytest
   ```
4. **Format code**
   ```bash
   black .
   flake8 .
   ```

### Adding New Features

1. **Document Processors**: Extend `DocumentProcessor` class
2. **Vector Stores**: Implement `VectorStore` interface
3. **LLM Providers**: Extend `LLMProvider` class
4. **UI Components**: Add to `app.py`

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **Streamlit** for the amazing web framework
- **ChromaDB** and **FAISS** for vector storage
- **Sentence Transformers** for embeddings
- **Tesseract** and **EasyOCR** for OCR capabilities
- **OpenAI**, **Groq**, and **Hugging Face** for LLM APIs

## 📞 Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the logs in `data/logs/`
3. Enable debug mode in the UI for detailed error information

---

**Happy chatting with your documents! 🚀**
