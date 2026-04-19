# 📊 Document-Based LLM Evaluation System

## Overview

The evaluation system has been **upgraded** to test LLM models on **your actual uploaded documents** instead of hardcoded test questions. This provides **real-world accuracy metrics** based on how well models extract information from your specific documents.

---

## 🎯 How It Works

### **1. Upload Documents**
- Go to **"📁 Upload Documents"** tab
- Upload your PDFs, DOCX, TXT, CSV, or image files
- System processes and stores documents in vector database

### **2. Chat with Documents**
- Go to **"💬 Chat"** tab
- Ask questions about your uploaded documents (minimum 5-10 questions recommended)
- System saves all your questions in chat history

### **3. Run Evaluation**
- Go to **"📈 Evaluation"** tab
- Click **"▶️ Run Document Evaluation (X questions)"** button
- System evaluates all configured models using your actual chat questions

### **4. View Results**
- See which models best answer questions from YOUR documents
- Compare accuracy, precision, recall, and F1-scores
- Download detailed results and visualizations

---

## 📈 Evaluation Metrics Explained

### **What Gets Evaluated:**

| Metric | What It Measures | DocXplore Context |
|--------|------------------|-------------------|
| **Accuracy** | Overall correctness of answers | % of questions answered correctly from your documents |
| **Precision** | Reliability of provided answers | When model answers, how often it's factually correct (no hallucinations) |
| **Recall** | Completeness of information retrieval | % of document information successfully found and answered |
| **F1-Score** | Balance of precision and recall | Overall quality of document Q&A performance |

### **How Similarity Is Calculated:**

The system compares each model's answer to the **actual document content** using:

1. **Substring Match** (95% score): Model's answer contains exact phrases from document
2. **Keyword Matching** (50-90% score): Key terms from document appear in answer
3. **Sequence Similarity** (0-100% score): Character-level text similarity
4. **Threshold**: Answers ≥70% similar = "correct"

---

## 🔍 Example Evaluation Flow

### **Scenario: User uploads "Project_Proposal.pdf"**

**Step 1: User Chats**
```
Q1: "What is the project budget?"
Q2: "Who is the project manager?"
Q3: "What are the deliverables?"
Q4: "When is the deadline?"
Q5: "What is the client name?"
```

**Step 2: System Retrieves Ground Truth from Document**
```
Q1 → Searches vector store → Finds: "$120,000" in document
Q2 → Searches vector store → Finds: "Sarah Johnson" in document
Q3 → Searches vector store → Finds: "Mobile app, API, Dashboard"
...
```

**Step 3: System Tests Each Model**
```
GPT-4 answers Q1 → "$120,000" → ✅ 100% match
GPT-4 answers Q2 → "Sarah Johnson leads..." → ✅ 95% match
GPT-4 answers Q3 → "Mobile app and API" → ⚠️ 68% match (missed Dashboard)
...
```

**Step 4: Calculate Metrics**
```
GPT-4 Results:
- 3 correct (≥70%)
- 1 partial (below 70%)
- 1 missed

Accuracy: 3/5 = 60%
Precision: 3/4 = 75%
Recall: 3/4 = 75%
F1-Score: 0.75
```

---

## 💡 Key Differences from Old System

| Feature | Old System | New System |
|---------|-----------|------------|
| **Test Questions** | 10 hardcoded general knowledge questions | Your actual chat questions from documents |
| **Ground Truth** | Predefined correct answers | Actual content from uploaded documents |
| **Evaluation Context** | Generic ("What is capital of France?") | Document-specific ("What is the project budget?") |
| **Data Source** | Static benchmark | Dynamic user documents |
| **Relevance** | Generic LLM capability | Real-world document Q&A performance |

---

## 🚀 Usage Instructions

### **Prerequisites:**
1. ✅ Documents uploaded and processed
2. ✅ At least 5-10 chat questions asked
3. ✅ API keys configured (OpenAI and/or Groq)

### **Running Evaluation:**

```python
# Automatic - via Streamlit UI
1. Navigate to "📈 Evaluation" tab
2. Click "▶️ Run Document Evaluation"
3. Wait for completion (~1-3 minutes)
4. View results in interactive dashboard
```

### **Results Location:**
```
evaluation_results/
├── document_evaluation_20241030_183045.json  # Latest results
├── document_evaluation_20241030_175230.json  # Previous run
└── ...
```

---

## 📊 Results Interpretation

### **High Accuracy (>85%)**
✅ Model reliably extracts correct information from your documents  
✅ Suitable for production use with your document types  
✅ Low risk of hallucinations

### **Medium Accuracy (70-85%)**
⚠️ Model generally performs well but may miss some details  
⚠️ Review critical use cases manually  
⚠️ Consider for non-critical applications

### **Low Accuracy (<70%)**
❌ Model struggles with your document format/content  
❌ High risk of incorrect information  
❌ Not recommended for this document type

---

## 🎯 Best Practices

1. **Ask Diverse Questions**: Cover different sections, data types (numbers, names, dates, descriptions)
2. **Test Multiple Document Types**: PDFs, DOCX, tables, images to get comprehensive results
3. **Sufficient Sample Size**: Minimum 10-15 questions for reliable metrics
4. **Re-evaluate Periodically**: Test new models or document types as they're added
5. **Compare Results**: Use metrics to choose the best model for your specific use case

---

## 🔧 Technical Details

### **Code Files:**
- **`evaluate_models_on_documents.py`**: Document-based evaluation engine
- **`src/ui/app.py`**: Streamlit integration (Evaluation tab)
- **`src/storage/vector_store_manager.py`**: Document retrieval
- **`src/llm/chat_manager.py`**: Model inference

### **Evaluation Process:**
1. Load chat history from `st.session_state.chat_history`
2. For each question, retrieve ground truth from vector store
3. Call each model with document context
4. Calculate similarity between model answer and ground truth
5. Aggregate metrics: accuracy, precision, recall, F1
6. Save results to JSON and display in UI

---

## 📝 Sample Results Format

```json
{
  "evaluation_date": "2024-10-30 18:30:45",
  "test_cases_count": 12,
  "document_stats": {
    "total_documents": 3,
    "total_chunks": 45
  },
  "model_results": {
    "openai": {
      "GPT-4": {
        "accuracy": 0.9167,
        "precision": 0.9167,
        "recall": 0.9167,
        "f1_score": 0.9167,
        "response_time": 1.234,
        "data_source": "user_documents"
      }
    },
    "groq": {
      "Llama-3.3-70B": {
        "accuracy": 0.8333,
        "precision": 0.9091,
        "recall": 0.8333,
        "f1_score": 0.8696
      }
    }
  }
}
```

---

## ❓ FAQ

**Q: Why do I need to chat first before evaluating?**  
A: The system uses your actual questions as test cases to ensure evaluation reflects real-world usage.

**Q: How many questions should I ask before evaluating?**  
A: Minimum 5-10 questions. More questions = more reliable metrics.

**Q: Can I evaluate without API keys?**  
A: No, the system needs API access to test models. Configure keys in `.env` file.

**Q: What if my documents are very long?**  
A: The system uses the top 1000 characters of relevant content for each question to stay within token limits.

**Q: How is this different from the chat tab?**  
A: Chat tab uses ONE model. Evaluation tab tests ALL models on ALL questions to compare performance.

---

## 🎉 Benefits

✅ **Real-World Accuracy**: Test on YOUR documents, not generic benchmarks  
✅ **Automated Testing**: No manual question creation needed  
✅ **Comprehensive Comparison**: See which model works best for your use case  
✅ **Production-Ready**: Confidence in model selection for deployment  
✅ **Cost Optimization**: Choose the most cost-effective model that meets your accuracy needs

---

**Ready to evaluate? Upload documents → Chat → Evaluate! 🚀**
