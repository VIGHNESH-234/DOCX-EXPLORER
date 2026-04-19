"""
Multimodal RAG Chat System - Main Streamlit Application
A comprehensive document processing and chat system supporting multiple file formats.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import streamlit as st
import pandas as pd
import logging
import subprocess
import json
import time
import io
import os
from typing import List, Dict, Optional, Any
from pathlib import Path
import traceback

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from src.processors.data_extractor.pdf_content_extractor import create_dataframe_from_pdf, process_uploaded_pdf
from src.processors.analysis.query_analyzer import QueryAnalyzer
 


# Configure page
st.set_page_config(
    page_title="Multimodal RAG Chat System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import custom modules
try:
    import sys
    from pathlib import Path
    # Add src directory to path
    src_path = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(src_path))
    
    from src.core.config import settings, SUPPORTED_FILE_TYPES, validate_api_keys
    from src.processors.document_processor import DocumentProcessor, process_uploaded_file
    from src.storage.vector_store import get_vector_store_manager
    from src.integrations.llm_integration import get_chat_manager
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize session state
def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'documents_processed' not in st.session_state:
        st.session_state.documents_processed = []
    
    if 'vector_store_ready' not in st.session_state:
        st.session_state.vector_store_ready = False
    
    if 'processing_status' not in st.session_state:
        st.session_state.processing_status = {}
    
    if 'selected_model' not in st.session_state:
        st.session_state.selected_model = settings.DEFAULT_LLM_MODEL
    
    if 'content_filter' not in st.session_state:
        st.session_state.content_filter = "mixed"

def display_header():
    """Display the application header."""
    st.title("🤖 Multimodal RAG Chat System")
    st.markdown("""
    **Upload documents and chat with your content!** 
    
    Supports: PDF, DOC/DOCX, CSV, TXT, and Images (JPG, PNG, TIFF) with OCR capabilities.
    """)

def display_sidebar():
    """Display the sidebar with configuration options."""
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # API Key Status
        st.subheader("🔑 API Status")
        api_status = validate_api_keys()
        
        for service, available in api_status.items():
            status_icon = "✅" if available else "❌"
            st.write(f"{status_icon} {service.title()}: {'Available' if available else 'Not configured'}")
        
        if not any(api_status.values()):
            st.warning("⚠️ No API keys configured! Please set up at least one API key in your .env file.")
            st.info("💡 You can still use local models if Ollama is running.")
        
        st.divider()
        
        # Model Selection
        st.subheader("🧠 Model Selection")
        chat_manager = get_chat_manager()
        available_models = chat_manager.get_available_models()
        
        if available_models:
            # Flatten model options
            model_options = []
            for provider, models in available_models.items():
                for model in models:
                    model_options.append(f"{provider}/{model}")
            
            selected = st.selectbox(
                "Choose LLM Model:",
                options=model_options,
                index=0 if model_options else None,
                help="Select the language model for generating responses"
            )
            
            if selected:
                st.session_state.selected_model = selected.split('/', 1)[1]
        else:
            st.error("No models available. Please configure API keys.")
        
        st.divider()
        
        # Content Filter
        st.subheader("🔍 Response Filter")
        st.session_state.content_filter = st.selectbox(
            "Content Type Filter:",
            options=["mixed", "text", "image", "table"],
            index=0,
            help="Filter responses by content type"
        )
        
        st.divider()
        
        # Vector Store Stats
        st.subheader("📊 Document Stats")
        if st.session_state.vector_store_ready:
            try:
                vector_manager = get_vector_store_manager()
                stats = vector_manager.get_stats()
                st.metric("Documents Indexed", stats.get('total_documents', 0))
                st.write(f"**Store Type:** {stats.get('collection_name', 'Unknown')}")
            except Exception as e:
                st.error(f"Error getting stats: {e}")
        else:
            st.info("No documents processed yet")
        
        # Clear Data
        if st.button("🗑️ Clear All Data", type="secondary"):
            if st.session_state.vector_store_ready:
                try:
                    vector_manager = get_vector_store_manager()
                    vector_manager.clear_collection()
                    st.session_state.vector_store_ready = False
                    st.session_state.documents_processed = []
                    st.session_state.chat_history = []
                    st.success("All data cleared!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error clearing data: {e}")

def display_file_upload():
    """Display file upload interface."""
    st.header("📁 Document Upload")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=list(set(ext.lstrip('.') for exts in SUPPORTED_FILE_TYPES.values() for ext in exts)),
        accept_multiple_files=True,
        help=f"Supported formats: {', '.join(SUPPORTED_FILE_TYPES.keys())}"
    )
    
    if uploaded_files:
        st.write(f"**{len(uploaded_files)} file(s) selected:**")
        for file in uploaded_files:
            st.write(f"- {file.name} ({file.size:,} bytes)")
        
        # Processing options
        col1, col2, col3 = st.columns(3)
        with col1:
            extract_images = st.checkbox("Extract Images", value=True)
        with col2:
            use_ocr = st.checkbox("Use OCR", value=True)
        with col3:
            chunk_text = st.checkbox("Chunk Large Text", value=True)
        
        # Process files
        if st.button("🚀 Process Documents", type="primary"):
            process_uploaded_documents(uploaded_files, extract_images, use_ocr, chunk_text)

def process_uploaded_documents(uploaded_files, extract_images: bool, use_ocr: bool, chunk_text: bool):
    """Process uploaded documents and add to vector store."""
    if not uploaded_files:
        return
    
    # Initialize document processor
    doc_processor = DocumentProcessor()
    vector_manager = get_vector_store_manager()
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    processed_count = 0
    total_files = len(uploaded_files)
    all_dataframes = []
    
    for i, uploaded_file in enumerate(uploaded_files):
        try:
            status_text.text(f"Processing {uploaded_file.name}...")
            
            # Read file bytes
            file_bytes = uploaded_file.read()
            
            # Process document
            df = process_uploaded_file(
                file_bytes, 
                uploaded_file.name,
                extract_images=extract_images,
                use_ocr=use_ocr,
                chunk_text=chunk_text
            )
            
            if not df.empty:
                all_dataframes.append(df)
                processed_count += 1
                
                # Add to session state
                st.session_state.documents_processed.append({
                    'name': uploaded_file.name,
                    'size': uploaded_file.size,
                    'chunks': len(df),
                    'timestamp': time.time()
                })
            
            # Update progress
            progress_bar.progress((i + 1) / total_files)
            
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {str(e)}")
            logger.error(f"Error processing {uploaded_file.name}: {traceback.format_exc()}")
    
    # Combine all dataframes and add to vector store
    if all_dataframes:
        try:
            status_text.text("Adding documents to vector store...")
            combined_df = pd.concat(all_dataframes, ignore_index=True)
        
        # Add to vector store
            vector_manager.add_dataframe(combined_df)
            st.session_state.vector_store_ready = True

        # 🔑 Save processed data for visualization tab
            st.session_state.processed_dfs = all_dataframes
        
        # Success message
            status_text.text("")
            progress_bar.empty()
        
            st.success(f"✅ Successfully processed {processed_count}/{total_files} documents!")
            st.info(f"📊 Added {len(combined_df)} content chunks to the knowledge base.")

            
            # Display processing summary
            with st.expander("📋 Processing Summary"):
                st.dataframe(combined_df[['source', 'content_type', 'token_count']].head(10))
            
        except Exception as e:
            st.error(f"Error adding documents to vector store: {str(e)}")
            logger.error(f"Vector store error: {traceback.format_exc()}")
    else:
        st.warning("No documents were successfully processed.")
        
def extract_tables_from_df(df: pd.DataFrame):
    """Try extracting tables from the text column of your existing extractor output."""
    tables = []
    for _, row in df.iterrows():
        text = row.get("text", "")
        try:
            parsed = pd.read_html(text)  # detect HTML-like tables inside text
            tables.extend(parsed)
        except:
            continue
    return tables

# ---------- Helper Functions for Analysis Tab ---------- #
def visualize_tables(tables: list[pd.DataFrame]):
    """Display tables and generate multiple visualizations for numeric data."""
    for i, df in enumerate(tables):
        st.subheader(f"Table {i+1}")
        st.dataframe(df)

        # Convert numeric columns
        numeric_cols = []
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                if df[col].notna().sum() > 0:
                    numeric_cols.append(col)
            except:
                continue

        if numeric_cols:
            st.markdown("**Visualizations:**")
            for col in numeric_cols:
                st.markdown(f"**Column:** {col}")

                # Bar chart
                fig, ax = plt.subplots()
                sns.barplot(x=df.index, y=df[col].fillna(0), ax=ax)
                ax.set_title(f"{col} - Bar Chart")
                st.pyplot(fig)

                # Line chart
                fig, ax = plt.subplots()
                sns.lineplot(x=df.index, y=df[col].fillna(0), ax=ax, marker='o')
                ax.set_title(f"{col} - Line Chart")
                st.pyplot(fig)

                # Pie chart (if values make sense)
                if df[col].sum() > 0:
                    fig, ax = plt.subplots()
                    ax.pie(df[col].fillna(0), labels=df.index, autopct='%1.1f%%')
                    ax.set_title(f"{col} - Pie Chart")
                    st.pyplot(fig)
        else:
            st.info("No numeric data detected for visualization in this table.")


def display_chat_interface():
    """Display the main chat interface."""
    st.header("💬 Chat with Your Documents")
    
    if not st.session_state.vector_store_ready:
        st.info("👆 Please upload and process some documents first to start chatting!")
        return
    
    # Chat history display
    chat_container = st.container()
    
    with chat_container:
        for i, message in enumerate(st.session_state.chat_history):
            if message['role'] == 'user':
                with st.chat_message("user"):
                    st.write(message['content'])
            else:
                with st.chat_message("assistant"):
                    st.write(message['content'])
                    
                    # Show sources if available
                    if 'sources' in message and message['sources']:
                        with st.expander("📚 Sources"):
                            for source in message['sources']:
                                st.write(f"- **{source['source']}** (Page {source['page']}, Score: {source['score']:.3f})")
    
    # Chat input
    user_input = st.chat_input("Ask a question about your documents...")
    
    if user_input:
        handle_user_input(user_input)

def handle_user_input(user_input: str):
    """Handle user input and generate response."""
    # Add user message to history
    st.session_state.chat_history.append({
        'role': 'user',
        'content': user_input,
        'timestamp': time.time()
    })
    
    # Display user message immediately
    with st.chat_message("user"):
        st.write(user_input)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Search vector store
                vector_manager = get_vector_store_manager()
                
                # Enhance query for better section finding
                enhanced_query = enhance_query_for_sections(user_input)
                
                if st.session_state.content_filter == "mixed":
                    search_results = vector_manager.search_mixed(enhanced_query, k=5)
                else:
                    search_results = vector_manager.search_by_content_type(
                        enhanced_query, 
                        st.session_state.content_filter, 
                        k=5
                    )
                
                # Prepare context
                context = prepare_context(search_results)
                
                if not context.strip():
                    return "I couldn't find any relevant information in the uploaded documents. Please make sure you have uploaded documents and they have been processed successfully."
                
                # Generate response
                chat_manager = get_chat_manager()
                response = chat_manager.generate_response(
                    user_input,
                    context=context,
                    preferred_model=st.session_state.selected_model
                )
                
                # Display response
                st.write(response)
                
                # Prepare sources for display
                sources = extract_sources(search_results)
                
                # Show sources
                if sources:
                    with st.expander("📚 Sources"):
                        for source in sources[:5]:  # Show top 5 sources
                            st.write(f"- **{source['source']}** (Page {source['page']}, Score: {source['score']:.3f})")
                            if source.get('content_type'):
                                st.write(f"  *Type: {source['content_type']}*")
                
                # Add to chat history
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': response,
                    'sources': sources,
                    'timestamp': time.time()
                })
                
            except Exception as e:
                error_msg = f"Sorry, I encountered an error: {str(e)}"
                st.error(error_msg)
                logger.error(f"Chat error: {traceback.format_exc()}")
                
                # Add error to history
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'content': error_msg,
                    'timestamp': time.time()
                })

def enhance_query_for_sections(query: str) -> str:
    """Enhance queries to better find specific document sections."""
    query_lower = query.lower()
    
    # Map common section requests to better search terms
    section_mappings = {
        'abstract': 'abstract introduction summary overview',
        'conclusion': 'conclusion conclusions findings results summary',
        'methodology': 'methodology method approach implementation design',
        'introduction': 'introduction background problem statement',
        'results': 'results findings outcomes evaluation performance',
        'literature review': 'literature review related work background study',
        'references': 'references bibliography citations',
        'acknowledgment': 'acknowledgment acknowledgement thanks gratitude'
    }
    
    # Check if query is asking for a specific section
    for section, enhanced_terms in section_mappings.items():
        if section in query_lower:
            # Prioritize content-heavy terms over references
            return f"{enhanced_terms} -table -contents -list"
    
    return query

def prepare_context(search_results) -> str:
    """Prepare context string from search results with intelligent content sizing."""
    context_parts = []
    max_total_context = 8000  # Maximum total context length
    current_length = 0
    
    def get_dynamic_content_limit(content_length: int, remaining_space: int) -> int:
        """Calculate dynamic content limit based on document size and remaining space."""
        # For small documents (< 3000 chars), include most of it
        if content_length <= 3000:
            return min(content_length, remaining_space - 100)  # Leave some space for formatting
        
        # For medium documents (3000-10000 chars), include substantial portion
        elif content_length <= 10000:
            return min(3000, remaining_space - 100)
        
        # For large documents (> 10000 chars), include key portions
        else:
            return min(2000, remaining_space - 100)
    
    if isinstance(search_results, dict):
        # Mixed results
        for content_type, results in search_results.items():
            if results and current_length < max_total_context:
                context_parts.append(f"\n--- {content_type.upper()} CONTENT ---")
                current_length += len(f"\n--- {content_type.upper()} CONTENT ---")
                
                for result in results[:3]:  # Top 3 per type
                    if current_length >= max_total_context:
                        break
                        
                    remaining_space = max_total_context - current_length
                    content_limit = get_dynamic_content_limit(len(result['content']), remaining_space)
                    
                    if content_limit > 0:
                        source_line = f"Source: {result['metadata'].get('source', 'Unknown')}"
                        content_line = f"Content: {result['content'][:content_limit]}..."
                        
                        context_parts.append(source_line)
                        context_parts.append(content_line)
                        context_parts.append("")
                        
                        current_length += len(source_line) + len(content_line) + 2  # +2 for newlines
    else:
        # Single content type results
        for result in search_results[:5]:  # Top 5 results
            if current_length >= max_total_context:
                break
                
            remaining_space = max_total_context - current_length
            content_limit = get_dynamic_content_limit(len(result['content']), remaining_space)
            
            if content_limit > 0:
                source_line = f"Source: {result['metadata'].get('source', 'Unknown')}"
                content_line = f"Content: {result['content'][:content_limit]}..."
                
                context_parts.append(source_line)
                context_parts.append(content_line)
                context_parts.append("")
                
                current_length += len(source_line) + len(content_line) + 2
    
    return "\n".join(context_parts)

def extract_sources(search_results) -> List[Dict]:
    """Extract source information from search results."""
    sources = []
    
    if isinstance(search_results, dict):
        # Mixed results
        for content_type, results in search_results.items():
            for result in results:
                sources.append({
                    'source': result['metadata'].get('source', 'Unknown'),
                    'page': result['metadata'].get('page', 1),
                    'score': result.get('score', 0),
                    'content_type': content_type
                })
    else:
        # Single content type results
        for result in search_results:
            sources.append({
                'source': result['metadata'].get('source', 'Unknown'),
                'page': result['metadata'].get('page', 1),
                'score': result.get('score', 0),
                'content_type': result['metadata'].get('content_type', 'unknown')
            })
    
    # Sort by score (descending)
    sources.sort(key=lambda x: x['score'], reverse=True)
    return sources

def display_footer():
    """Display application footer."""
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.8em;'>
        <p>🤖 Multimodal RAG Chat System | Built with Streamlit</p>
        <p>Supports PDF, DOC/DOCX, CSV, TXT, and Images with OCR</p>
    </div>
    """, unsafe_allow_html=True)
    
# --- Tab 3: Analysis & Visualization ---
import streamlit as st
from src.processors.data_extractor.pdf_content_extractor import process_uploaded_pdf
from src.processors.analysis.query_analyzer import QueryAnalyzer

def display_tab3_analysis():
    st.header("📊 Document Analysis & Visualization")

    # Check if any documents were processed
    if 'documents_processed' not in st.session_state or not st.session_state.documents_processed:
        st.info("👆 Please upload and process some documents first in the 'Upload Documents' tab.")
        return

    # Iterate through processed documents
    for doc in st.session_state.documents_processed:
        st.subheader(f"📄 {doc['name']} Analysis")

        # Extracted text DataFrame
        df = doc.get('dataframe', None)
        if df is None or df.empty:
            st.warning("No text extracted from this document.")
            continue

        # Initialize QueryAnalyzer
        analyzer = QueryAnalyzer(df)

        # --- 1. Structured key-value extraction ---
        structured_df = analyzer.extract_key_value_pairs()
        if structured_df.empty:
            st.info("No structured numeric data detected in this document.")
        else:
            st.markdown("**Extracted Key-Value Data:**")
            st.dataframe(structured_df)

            # Visualize data
            st.markdown("**Visualizations:**")
            analyzer.visualize_data(structured_df)

            # Show actionable insights
            st.markdown("**Actionable Insights:**")
            insights = analyzer.actionable_insights()
            st.json(insights)

        # --- 2. Section-based analysis (optional) ---
        sections = analyzer.analyze_sections()
        st.markdown("**Section-wise Summary:**")
        for section, lines in sections.items():
            if not lines:
                continue
            st.markdown(f"**{section}:**")
            st.write(" ".join(lines[:5]))  # Show first few lines for brevity
            if len(lines) > 5:
                st.info(f"... {len(lines)-5} more lines hidden")

# To use inside main app:
# with tab3:
#     display_tab3_analysis()


def display_evaluation_tab():
    """Display comprehensive model comparison evaluation results."""
    st.header("📈 Model Performance Evaluation")
    st.markdown("""
    Evaluate OpenAI and Groq models based on **your actual uploaded documents** and chat queries.
    Models are tested on their ability to accurately extract and answer questions from your documents.
    """)

    # Check prerequisites
    if not st.session_state.vector_store_ready:
        st.warning("⚠️ **Please upload and process documents first** in the 'Upload Documents' tab before running evaluation.")
        st.info("💡 The evaluation system needs documents in the vector store to test model accuracy.")
        return
    
    if len(st.session_state.chat_history) == 0:
        st.warning("⚠️ **Please chat with your documents first** to generate test questions.")
        st.info("💡 The system uses your actual chat questions to evaluate how well each model answers from your documents.")
        st.markdown("**Suggested steps:**\n1. Go to the 'Chat' tab\n2. Ask at least 5-10 questions about your documents\n3. Return here to run the evaluation")
        return

    # Run evaluation button
    col1, col2 = st.columns([1, 3])
    with col1:
        eval_button_label = f"▶️ Run Document Evaluation ({len(st.session_state.chat_history)} questions)"
        if st.button(eval_button_label, type="primary", help="Evaluate models on your uploaded documents"):
            with st.spinner(f"Evaluating models on {len(st.session_state.chat_history)} questions from your chat history..."):
                try:
                    # Import document-based evaluator
                    sys.path.insert(0, str(ROOT))
                    from evaluate_models_on_documents import DocumentBasedEvaluator
                    
                    # Run evaluation with actual chat history
                    evaluator = DocumentBasedEvaluator()
                    results = evaluator.run_evaluation(st.session_state.chat_history)
                    
                    if 'error' in results:
                        st.error(f"❌ Evaluation failed: {results['error']}")
                    else:
                        st.success(f"✅ Evaluation completed! Tested {results['test_cases_count']} questions on {results['summary']['total_models_evaluated']} models")
                        st.balloons()
                        st.rerun()
                        
                except Exception as e:
                    st.error(f"Error running evaluation: {e}")
                    logger.error(f"Evaluation error: {traceback.format_exc()}")
                    with st.expander("🐛 Error Details"):
                        st.code(traceback.format_exc())

    
    with col2:
        st.info(f"💡 **Ready to evaluate:** {len(st.session_state.chat_history)} chat questions from your documents | API keys configured: {'✅' if os.getenv('OPENAI_API_KEY') or os.getenv('GROQ_API_KEY') else '❌'}")
    
    st.divider()
    
    # Load and display results
    def load_json(path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"Could not load {path.name}: {e}")
            return None
    
    # Find the latest evaluation results
    results_dir = ROOT / "evaluation_results"
    if not results_dir.exists():
        st.warning("📂 No evaluation results found. Click 'Run Document Evaluation' to generate results.")
        return
    
    # Get the latest JSON file (prioritize document-based evaluations)
    json_files = sorted(results_dir.glob("document_evaluation_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    
    # Fallback to old model comparison files if no document evaluations exist
    if not json_files:
        json_files = sorted(results_dir.glob("model_comparison_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    
    if not json_files:
        st.warning("📂 No evaluation results found. Click 'Run Model Evaluation' to generate results.")
        return
    
    latest_json = json_files[0]
    results = load_json(latest_json)
    
    if not results:
        st.error("Failed to load evaluation results.")
        return
    
    # Display evaluation metadata
    st.markdown(f"### 📊 Latest Evaluation Results")
    
    # Show evaluation type and context
    eval_type = results.get('summary', {}).get('evaluation_type', 'unknown')
    data_source = results.get('summary', {}).get('data_source', 'unknown')
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Evaluation Date", results.get('evaluation_date', 'Unknown').split()[0])
    with col2:
        st.metric("Models Tested", results.get('summary', {}).get('total_models_evaluated', 0))
    with col3:
        st.metric("Test Questions", results.get('test_cases_count', 0))
    with col4:
        doc_stats = results.get('document_stats', {})
        st.metric("Documents Used", doc_stats.get('total_documents', 'N/A'))
    
    # Show evaluation type badge
    if eval_type == 'document_based':
        st.success("✅ **Evaluation Type:** Document-Based (tested on your uploaded documents)")
        if 'document_stats' in results:
            with st.expander("📁 Document Context"):
                st.json(results['document_stats'])
    else:
        st.info("ℹ️ **Evaluation Type:** Benchmark-Based (tested on standard questions)")
    
    # Tab structure for different views
    view_tab1, view_tab2, view_tab3 = st.tabs(["📈 Overview", "📊 Detailed Metrics", "📥 Downloads"])
    
    with view_tab1:
        # Overall comparison charts
        st.markdown("#### 🏆 Model Performance Comparison")
        
        # Display generated comparison chart
        comparison_chart = results_dir / "model_comparison_chart.png"
        if comparison_chart.exists():
            st.image(str(comparison_chart), caption="Model Performance: Accuracy, Precision, and Recall", use_container_width=True)
        
        # Provider summary
        st.markdown("#### 📦 Provider Summary")
        provider_chart = results_dir / "provider_summary_chart.png"
        if provider_chart.exists():
            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(str(provider_chart), caption="Average Performance by Provider", use_container_width=True)
            with col2:
                st.markdown("##### Key Insights")
                # Extract provider data
                model_results = results.get('model_results', {})
                for provider, models in model_results.items():
                    if models:
                        avg_acc = sum(m.get('accuracy', 0) for m in models.values()) / len(models)
                        st.metric(f"{provider} Avg", f"{avg_acc:.3f}")
        
        # Performance heatmap
        st.markdown("#### 🌡️ Performance Heatmap")
        heatmap_path = results_dir / "performance_heatmap.png"
        if heatmap_path.exists():
            st.image(str(heatmap_path), caption="Comprehensive Model Performance Heatmap", use_container_width=True)
    
    with view_tab2:
        # Detailed metrics table
        st.markdown("#### 📋 Detailed Model Metrics")
        
        model_results = results.get('model_results', {})
        
        # Create comprehensive DataFrame
        rows = []
        for provider, models in model_results.items():
            for model_name, metrics in models.items():
                rows.append({
                    'Provider': provider,
                    'Model': model_name,
                    'Accuracy': metrics.get('accuracy', 0),
                    'Precision': metrics.get('precision', 0),
                    'Recall': metrics.get('recall', 0),
                    'F1-Score': metrics.get('f1_score', 0),
                    'Response Time (s)': metrics.get('response_time', 0),
                    'Cost Efficiency': metrics.get('cost_efficiency', 0),
                    'Tests Run': metrics.get('tests_run', 0),
                    'Data Source': metrics.get('data_source', 'unknown')
                })
        
        if rows:
            df = pd.DataFrame(rows)
            
            # Styled dataframe
            styled_df = df.style\
                .format({
                    'Accuracy': '{:.4f}',
                    'Precision': '{:.4f}',
                    'Recall': '{:.4f}',
                    'F1-Score': '{:.4f}',
                    'Response Time (s)': '{:.4f}',
                    'Cost Efficiency': '{:.4f}',
                    'Tests Run': '{:.0f}'
                })\
                .background_gradient(subset=['Accuracy'], cmap='RdYlGn', vmin=0.5, vmax=1.0)\
                .background_gradient(subset=['Precision', 'Recall'], cmap='Blues', vmin=0.5, vmax=1.0)\
                .background_gradient(subset=['Response Time (s)'], cmap='RdYlGn_r', vmin=0, vmax=3.0)
            
            st.dataframe(styled_df, use_container_width=True)
            
            # Highlight best performers
            st.markdown("#### 🏅 Best Performers")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                best_acc = df.loc[df['Accuracy'].idxmax()]
                st.metric(
                    "Best Accuracy",
                    f"{best_acc['Accuracy']:.3f}",
                    f"{best_acc['Model']}"
                )
            
            with col2:
                best_f1 = df.loc[df['F1-Score'].idxmax()]
                st.metric(
                    "Best F1-Score",
                    f"{best_f1['F1-Score']:.3f}",
                    f"{best_f1['Model']}"
                )
            
            with col3:
                fastest = df.loc[df['Response Time (s)'].idxmin()]
                st.metric(
                    "Fastest Response",
                    f"{fastest['Response Time (s)']:.3f}s",
                    f"{fastest['Model']}"
                )
            
            with col4:
                best_cost = df.loc[df['Cost Efficiency'].idxmax()]
                st.metric(
                    "Best Cost Efficiency",
                    f"{best_cost['Cost Efficiency']:.3f}",
                    f"{best_cost['Model']}"
                )
            
            # Interactive charts
            st.markdown("#### 📊 Interactive Visualizations")
            
            # Scatter plot: Accuracy vs Response Time
            fig1 = px.scatter(
                df,
                x='Response Time (s)',
                y='Accuracy',
                color='Provider',
                size='Cost Efficiency',
                hover_data=['Model'],
                title='Accuracy vs Response Time (size = cost efficiency)',
                labels={'Response Time (s)': 'Response Time (seconds)', 'Accuracy': 'Accuracy Score'}
            )
            fig1.update_layout(height=500)
            st.plotly_chart(fig1, use_container_width=True)
            
            # Grouped bar chart
            fig2 = px.bar(
                df,
                x='Model',
                y=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                barmode='group',
                title='Model Performance Metrics Comparison',
                labels={'value': 'Score', 'variable': 'Metric'}
            )
            fig2.update_layout(height=500, xaxis_tickangle=-45)
            st.plotly_chart(fig2, use_container_width=True)
            
            # Data source indicator
            st.markdown("#### 🔍 Data Source Information")
            data_source_counts = df['Data Source'].value_counts()
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Real API Tests", data_source_counts.get('real_api', 0))
            with col2:
                st.metric("Benchmark Estimates", data_source_counts.get('benchmark', 0))
            
            st.info("💡 **Note:** 'real_api' means actual API testing was performed. 'benchmark' indicates benchmark-based estimates were used.")
    
    with view_tab3:
        # Download options
        st.markdown("#### 📥 Download Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if latest_json.exists():
                st.download_button(
                    label="📄 Download JSON Results",
                    data=latest_json.read_bytes(),
                    file_name=latest_json.name,
                    mime="application/json"
                )
        
        with col2:
            comparison_chart = results_dir / "model_comparison_chart.png"
            if comparison_chart.exists():
                st.download_button(
                    label="📊 Download Comparison Chart",
                    data=comparison_chart.read_bytes(),
                    file_name="model_comparison_chart.png",
                    mime="image/png"
                )
        
        with col3:
            heatmap_path = results_dir / "performance_heatmap.png"
            if heatmap_path.exists():
                st.download_button(
                    label="🌡️ Download Heatmap",
                    data=heatmap_path.read_bytes(),
                    file_name="performance_heatmap.png",
                    mime="image/png"
                )
        
        # Full results JSON view
        st.markdown("#### 🔍 Full Results JSON")
        with st.expander("View Complete Results"):
            st.json(results)

def main():
    """Main app with 3 tabs."""
    # 🔑 Initialize session state first
    initialize_session_state()
    
    # Display header and sidebar
    display_header()
    display_sidebar()

    # Tab structure
    tab1, tab2, tab3, tab4 = st.tabs([
        "📁 Upload Documents",
        "💬 Chat",
        "📊 Analysis & Visualization",
        "📈 Evaluation"
    ])

    with tab1:
        display_file_upload()

    with tab2:
        display_chat_interface()

    with tab3:
        display_tab3_analysis()
    
    with tab4:
        display_evaluation_tab()
    
    
        

if __name__ == "__main__":
    main()
