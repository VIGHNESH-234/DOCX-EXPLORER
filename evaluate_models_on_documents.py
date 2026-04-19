"""
Dynamic Model Evaluation Based on User-Uploaded Documents
Evaluates LLM models using actual chat queries from Streamlit session
"""

import os
import sys
import json
import time
import logging
import traceback
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from datetime import datetime
from difflib import SequenceMatcher
import re

# Add project root to path
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

# Import project components
from src.storage.vector_store import get_vector_store_manager
from src.integrations.llm_integration import get_chat_manager
from src.core.config import settings

# External API imports
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentBasedEvaluator:
    """Evaluate LLM models on actual user-uploaded documents"""
    
    def __init__(self):
        self.results_dir = ROOT / "evaluation_results"
        self.results_dir.mkdir(exist_ok=True)
        
        # Initialize API clients
        self.openai_client = None
        self.groq_client = None
        
        if OPENAI_AVAILABLE and os.getenv('OPENAI_API_KEY'):
            self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        if GROQ_AVAILABLE and os.getenv('GROQ_API_KEY'):
            self.groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))
        
        # Initialize vector store and chat manager
        self.vector_manager = get_vector_store_manager()
        self.chat_manager = get_chat_manager()
        
        self.model_results = {
            'openai': {},
            'groq': {},
            'huggingface': {}
        }
    
    def load_chat_history(self, chat_history: List[Dict]) -> List[Dict]:
        """
        Extract test questions from user chat history
        
        Args:
            chat_history: List of chat messages from Streamlit session_state
            
        Returns:
            List of test cases with questions
        """
        test_cases = []
        
        for msg in chat_history:
            if msg['role'] == 'user':
                test_cases.append({
                    'question': msg['content'],
                    'timestamp': msg.get('timestamp', time.time())
                })
        
        logger.info(f"Loaded {len(test_cases)} test questions from chat history")
        return test_cases
    
    def get_ground_truth_from_documents(self, question: str, k: int = 3) -> Tuple[str, List[str]]:
        """
        Retrieve ground truth answer from uploaded documents using vector search
        
        Args:
            question: User's question
            k: Number of document chunks to retrieve
            
        Returns:
            Tuple of (ground_truth_answer, keywords)
        """
        try:
            # Search documents for relevant content
            search_results = self.vector_manager.search_mixed(question, k=k)
            
            if not search_results:
                return "", []
            
            # Extract content from top results
            ground_truth_chunks = []
            keywords = []
            
            for result in search_results:
                content = result.get('content', '').strip()
                if content:
                    ground_truth_chunks.append(content)
                    # Extract keywords (words longer than 3 chars)
                    words = re.findall(r'\b\w{4,}\b', content.lower())
                    keywords.extend(words[:5])  # Top 5 keywords per chunk
            
            # Combine chunks as ground truth
            ground_truth = " ".join(ground_truth_chunks)
            
            # Deduplicate keywords
            keywords = list(set(keywords))[:10]  # Top 10 unique keywords
            
            return ground_truth, keywords
            
        except Exception as e:
            logger.error(f"Error retrieving ground truth: {e}")
            return "", []
    
    def calculate_similarity(self, answer: str, ground_truth: str, keywords: List[str]) -> float:
        """
        Calculate similarity between model answer and ground truth from documents
        
        Args:
            answer: Model's generated answer
            ground_truth: Actual content from uploaded documents
            keywords: Key terms from document content
            
        Returns:
            Similarity score (0-1)
        """
        if not answer or not ground_truth:
            return 0.0
        
        answer_lower = answer.lower().strip()
        ground_truth_lower = ground_truth.lower().strip()
        
        # Method 1: Substring match with ground truth
        if ground_truth_lower[:100] in answer_lower or answer_lower[:100] in ground_truth_lower:
            return 0.95
        
        # Method 2: Keyword matching from document
        if keywords:
            keyword_matches = sum(1 for kw in keywords if kw.lower() in answer_lower)
            keyword_score = min(0.9, 0.5 + (keyword_matches / len(keywords)) * 0.4)
        else:
            keyword_score = 0.0
        
        # Method 3: Sequence matching (semantic similarity)
        seq_score = SequenceMatcher(None, answer_lower[:500], ground_truth_lower[:500]).ratio()
        
        # Return max of keyword and sequence score
        return max(keyword_score, seq_score)
    
    def call_model_with_context(self, model_name: str, provider: str, question: str, context: str) -> Tuple[Optional[str], float]:
        """
        Call LLM model with document context
        
        Args:
            model_name: Name of the model
            provider: 'openai' or 'groq'
            question: User's question
            context: Retrieved document context
            
        Returns:
            Tuple of (answer, response_time)
        """
        prompt = f"""Based on the following document context, answer the question.

Context:
{context}

Question: {question}

Answer:"""
        
        try:
            start_time = time.time()
            
            if provider == 'openai' and self.openai_client:
                response = self.openai_client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=200,
                    temperature=0.1
                )
                answer = response.choices[0].message.content.strip()
                
            elif provider == 'groq' and self.groq_client:
                response = self.groq_client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=200,
                    temperature=0.1
                )
                answer = response.choices[0].message.content.strip()
            else:
                return None, 0.0
            
            end_time = time.time()
            response_time = end_time - start_time
            
            return answer, response_time
            
        except Exception as e:
            logger.error(f"Error calling {model_name}: {e}")
            return None, 0.0
    
    def calculate_metrics(self, scores: List[float]) -> Dict[str, float]:
        """Calculate accuracy, precision, recall, F1 from similarity scores"""
        if not scores:
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0
            }
        
        # Threshold for correct answer
        threshold = 0.7
        
        # True Positives: scores above threshold
        tp = sum(1 for score in scores if score >= threshold)
        # False Positives: scores below threshold but model tried
        fp = sum(1 for score in scores if 0 < score < threshold)
        # False Negatives: no answer or very poor answer
        fn = sum(1 for score in scores if score == 0)
        
        total = len(scores)
        
        # Metrics
        accuracy = tp / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'accuracy': round(accuracy, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1_score, 4)
        }
    
    def evaluate_model_on_documents(self, model_name: str, provider: str, test_cases: List[Dict]) -> Dict[str, float]:
        """
        Evaluate a single model on user's uploaded documents
        
        Args:
            model_name: Model identifier
            provider: 'openai' or 'groq'
            test_cases: List of questions from chat history
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info(f"Evaluating {model_name} on {len(test_cases)} questions from documents...")
        
        scores = []
        response_times = []
        
        for test_case in test_cases:
            question = test_case['question']
            
            # Get ground truth from documents
            ground_truth, keywords = self.get_ground_truth_from_documents(question)
            
            if not ground_truth:
                logger.warning(f"No document content found for question: {question[:50]}...")
                scores.append(0.0)
                continue
            
            # Call model with document context
            answer, resp_time = self.call_model_with_context(
                model_name, provider, question, ground_truth[:1000]
            )
            
            if answer is None:
                scores.append(0.0)
                continue
            
            # Calculate similarity
            similarity = self.calculate_similarity(answer, ground_truth, keywords)
            scores.append(similarity)
            response_times.append(resp_time)
        
        # Calculate metrics
        metrics = self.calculate_metrics(scores)
        
        # Add response time
        avg_response_time = sum(response_times) / len(response_times) if response_times else 0.0
        metrics['response_time'] = round(avg_response_time, 4)
        
        # Add metadata
        metrics['tests_run'] = len(test_cases)
        metrics['data_source'] = 'user_documents'
        
        # Calculate cost efficiency (placeholder)
        if metrics['accuracy'] > 0:
            metrics['cost_efficiency'] = round(metrics['accuracy'] / (avg_response_time + 0.1), 4)
        else:
            metrics['cost_efficiency'] = 0.0
        
        logger.info(f"{model_name} - Accuracy: {metrics['accuracy']}, Precision: {metrics['precision']}")
        
        return metrics
    
    def run_evaluation(self, chat_history: List[Dict]) -> Dict:
        """
        Run full evaluation on all models using chat history
        
        Args:
            chat_history: User's chat history from Streamlit
            
        Returns:
            Complete evaluation results
        """
        logger.info("Starting document-based model evaluation...")
        
        # Extract test cases from chat history
        test_cases = self.load_chat_history(chat_history)
        
        if len(test_cases) == 0:
            logger.error("No chat history available for evaluation")
            return {
                'error': 'No chat history found. Please chat with documents first.',
                'evaluation_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        
        # Check if documents are available
        try:
            stats = self.vector_manager.get_stats()
            if stats.get('total_documents', 0) == 0:
                return {
                    'error': 'No documents in vector store. Please upload documents first.',
                    'evaluation_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
        except Exception as e:
            logger.error(f"Vector store not ready: {e}")
            return {
                'error': 'Vector store not initialized. Please upload and process documents.',
                'evaluation_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        
        # Evaluate OpenAI models
        openai_models = {
            'gpt-3.5-turbo': 'GPT-3.5-Turbo',
            'gpt-4': 'GPT-4',
            'gpt-4-turbo': 'GPT-4-Turbo'
        }
        
        if self.openai_client:
            for model_id, display_name in openai_models.items():
                try:
                    metrics = self.evaluate_model_on_documents(model_id, 'openai', test_cases)
                    self.model_results['openai'][display_name] = metrics
                except Exception as e:
                    logger.error(f"Error evaluating {display_name}: {e}")
        
        # Evaluate Groq models
        groq_models = {
            'llama-3.3-70b-versatile': 'Llama-3.3-70B',
            'gemma2-9b-it': 'Gemma2-9B'
        }
        
        if self.groq_client:
            for model_id, display_name in groq_models.items():
                try:
                    metrics = self.evaluate_model_on_documents(model_id, 'groq', test_cases)
                    self.model_results['groq'][display_name] = metrics
                except Exception as e:
                    logger.error(f"Error evaluating {display_name}: {e}")
        
        # Compile results
        results = {
            'evaluation_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'test_cases_count': len(test_cases),
            'document_stats': stats,
            'model_results': self.model_results,
            'summary': {
                'total_models_evaluated': sum(len(models) for models in self.model_results.values()),
                'evaluation_type': 'document_based',
                'data_source': 'user_uploaded_documents'
            }
        }
        
        # Save results
        self.save_results(results)
        
        return results
    
    def save_results(self, results: Dict):
        """Save evaluation results to JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.results_dir / f"document_evaluation_{timestamp}.json"
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to: {output_file}")


def main():
    """Main evaluation function - to be called from Streamlit"""
    evaluator = DocumentBasedEvaluator()
    
    # This will be called from Streamlit with actual chat history
    # For standalone testing, we'll show an error
    print("This script should be called from the Streamlit app with chat history.")
    print("Use the 'Run Document Evaluation' button in the Evaluation tab.")


if __name__ == "__main__":
    main()
