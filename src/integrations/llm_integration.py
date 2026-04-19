"""
LLM integration for multimodal RAG chat system.
Supports multiple free and freemium LLM providers.
"""

import os
import logging
import json
import time
from typing import List, Dict, Optional, Union, Any
import requests
from dataclasses import dataclass
from tenacity import retry, stop_after_attempt, wait_exponential

from src.core.config import settings, get_api_key, LLM_MODELS

# Configure logging
logger = logging.getLogger(__name__)

@dataclass
class ChatMessage:
    """Represents a chat message."""
    role: str  # 'user', 'assistant', 'system'
    content: str
    timestamp: Optional[float] = None

class LLMProvider:
    """Base class for LLM providers."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.api_key = None
    
    def generate_response(self, messages: List[ChatMessage], **kwargs) -> str:
        """Generate response from messages."""
        raise NotImplementedError
    
    def is_available(self) -> bool:
        """Check if the provider is available."""
        return bool(self.api_key)

class OpenAIProvider(LLMProvider):
    """OpenAI GPT provider."""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        super().__init__(model_name)
        self.api_key = get_api_key("openai")
        
        if self.api_key:
            try:
                import openai
                self.client = openai.OpenAI(api_key=self.api_key)
                logger.info(f"OpenAI provider initialized with model: {model_name}")
            except ImportError:
                logger.error("OpenAI library not available. Install with: pip install openai")
                self.api_key = None
    
    def generate_response(self, messages: List[ChatMessage], **kwargs) -> str:
        """Generate response using OpenAI API."""
        if not self.api_key:
            raise ValueError("OpenAI API key not configured")
        
        try:
            # Convert messages to OpenAI format
            openai_messages = []
            for msg in messages:
                openai_messages.append({
                    "role": msg.role,
                    "content": msg.content
                })
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=openai_messages,
                temperature=kwargs.get('temperature', settings.RESPONSE_TEMPERATURE),
                max_tokens=kwargs.get('max_tokens', settings.MAX_RESPONSE_TOKENS)
            )
            
            return response.choices[0].message.content or ""
            
        except Exception as e:
            logger.error(f"OpenAI API error: {str(e)}")
            raise

class GroqProvider(LLMProvider):
    """Groq provider for fast inference."""
    
    def __init__(self, model_name: str = "llama2-70b-4096"):
        super().__init__(model_name)
        self.api_key = get_api_key("groq")
        
        if self.api_key:
            try:
                import groq
                self.client = groq.Groq(api_key=self.api_key)
                logger.info(f"Groq provider initialized with model: {model_name}")
            except ImportError:
                logger.error("Groq library not available. Install with: pip install groq")
                self.api_key = None
    
    def generate_response(self, messages: List[ChatMessage], **kwargs) -> str:
        """Generate response using Groq API."""
        if not self.api_key:
            raise ValueError("Groq API key not configured")
        
        try:
            # Convert messages to Groq format
            groq_messages = []
            for msg in messages:
                groq_messages.append({
                    "role": msg.role,
                    "content": msg.content
                })
            
            # Generate response
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=groq_messages,
                temperature=kwargs.get('temperature', settings.RESPONSE_TEMPERATURE),
                max_tokens=kwargs.get('max_tokens', settings.MAX_RESPONSE_TOKENS)
            )
            
            return response.choices[0].message.content or ""
            
        except Exception as e:
            logger.error(f"Groq API error: {str(e)}")
            raise

class HuggingFaceProvider(LLMProvider):
    """Hugging Face Inference API provider."""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        super().__init__(model_name)
        self.api_key = get_api_key("huggingface")
        self.api_url = f"https://api-inference.huggingface.co/models/{model_name}"
        
        if self.api_key:
            logger.info(f"HuggingFace provider initialized with model: {model_name}")
    
    def generate_response(self, messages: List[ChatMessage], **kwargs) -> str:
        """Generate response using Hugging Face Inference API."""
        if not self.api_key:
            raise ValueError("Hugging Face API key not configured")
        
        try:
            # Combine messages into a single prompt
            prompt = ""
            for msg in messages:
                if msg.role == "user":
                    prompt += f"User: {msg.content}\n"
                elif msg.role == "assistant":
                    prompt += f"Assistant: {msg.content}\n"
                elif msg.role == "system":
                    prompt = f"System: {msg.content}\n" + prompt
            
            prompt += "Assistant:"
            
            # Make API request
            headers = {"Authorization": f"Bearer {self.api_key}"}
            payload = {
                "inputs": prompt,
                "parameters": {
                    "temperature": kwargs.get('temperature', settings.RESPONSE_TEMPERATURE),
                    "max_new_tokens": kwargs.get('max_tokens', settings.MAX_RESPONSE_TOKENS),
                    "return_full_text": False
                }
            }
            
            response = requests.post(self.api_url, headers=headers, json=payload)
            response.raise_for_status()
            
            result = response.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("generated_text", "").strip()
            else:
                return "Sorry, I couldn't generate a response."
            
        except Exception as e:
            logger.error(f"Hugging Face API error: {str(e)}")
            raise

class LocalLLMProvider(LLMProvider):
    """Local LLM provider using Ollama or similar."""
    
    def __init__(self, model_name: str = "mistral", base_url: str = "http://localhost:11434"):
        super().__init__(model_name)
        self.base_url = base_url
        self.api_key = "local"  # Always available if service is running
    
    def generate_response(self, messages: List[ChatMessage], **kwargs) -> str:
        """Generate response using local LLM service."""
        try:
            # Check if Ollama is running
            health_response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if health_response.status_code != 200:
                raise ConnectionError("Local LLM service not available")
            
            # Prepare messages
            prompt = ""
            for msg in messages:
                if msg.role == "user":
                    prompt += f"User: {msg.content}\n"
                elif msg.role == "assistant":
                    prompt += f"Assistant: {msg.content}\n"
                elif msg.role == "system":
                    prompt = f"System: {msg.content}\n" + prompt
            
            prompt += "Assistant:"
            
            # Generate response
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": kwargs.get('temperature', settings.RESPONSE_TEMPERATURE),
                    "num_predict": kwargs.get('max_tokens', settings.MAX_RESPONSE_TOKENS)
                }
            }
            
            response = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=180)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "").strip()
            
        except Exception as e:
            logger.error(f"Local LLM error: {str(e)}")
            # Return fallback response
            return "I'm sorry, but I'm having trouble connecting to the local language model. Please check if Ollama is running."
    
    def is_available(self) -> bool:
        """Check if local LLM service is available."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False

class LLMManager:
    """Manager for multiple LLM providers with automatic fallback."""
    
    def __init__(self, model_name: str = "mistral", api_base: str = "http://localhost:11434"):
        self.model_name = model_name
        self.api_base = api_base
        self.providers = {}
        self._initialize_providers()
        self._verify_connection()

    def _initialize_providers(self):
        """Initialize all available providers."""
        # Groq (prioritize first)
        if get_api_key("groq"):
            self.providers["groq"] = {
                "llama-3.3-70b-versatile": GroqProvider("llama-3.3-70b-versatile"),
                "gemma2-9b-it": GroqProvider("gemma2-9b-it")
            }
        
        # OpenAI (secondary)
        if get_api_key("openai"):
            self.providers["openai"] = {
                "gpt-3.5-turbo": OpenAIProvider("gpt-3.5-turbo"),
                "gpt-4": OpenAIProvider("gpt-4"),
                "gpt-4-turbo": OpenAIProvider("gpt-4-turbo")
            }
        
        # Hugging Face
        if get_api_key("huggingface"):
            self.providers["huggingface"] = {
                "microsoft/DialoGPT-medium": HuggingFaceProvider("microsoft/DialoGPT-medium"),
                "google/flan-t5-large": HuggingFaceProvider("google/flan-t5-large")
            }
        
        # Local LLM (always try to initialize)
        local_provider = LocalLLMProvider()
        if local_provider.is_available():
            self.providers["local"] = {
                "llama2": local_provider
            }
        
        logger.info(f"Initialized LLM providers: {list(self.providers.keys())}")
    
    def _verify_connection(self) -> bool:
        """Verify connection to local LLM server."""
        try:
            response = requests.get(f"{self.api_base}/api/tags")
            response.raise_for_status()
            logger.info("Successfully connected to local LLM server")
            return True
        except Exception as e:
            logger.warning(f"Could not connect to local LLM server: {e}")
            return False
    
    def get_available_models(self) -> Dict[str, List[str]]:
        """Get all available models by provider."""
        available = {}
        for provider_name, models in self.providers.items():
            available_models = []
            for model_name, provider in models.items():
                if provider.is_available():
                    available_models.append(model_name)
            if available_models:
                available[provider_name] = available_models
        return available
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def generate_response(self, 
                         messages: List[ChatMessage], 
                         preferred_model: Optional[str] = None,
                         **kwargs) -> str:
        """Generate response with automatic fallback."""
        
        # Try preferred model first
        if preferred_model:
            provider = self._get_provider_for_model(preferred_model)
            if provider and provider.is_available():
                try:
                    return provider.generate_response(messages, **kwargs)
                except Exception as e:
                    logger.warning(f"Preferred model {preferred_model} failed: {e}")
        
        # Try default model
        default_model = settings.DEFAULT_LLM_MODEL
        provider = self._get_provider_for_model(default_model)
        if provider and provider.is_available():
            try:
                return provider.generate_response(messages, **kwargs)
            except Exception as e:
                logger.warning(f"Default model {default_model} failed: {e}")
        
        # Fallback to any available provider
        for provider_name, models in self.providers.items():
            for model_name, provider in models.items():
                if provider.is_available():
                    try:
                        logger.info(f"Falling back to {model_name}")
                        return provider.generate_response(messages, **kwargs)
                    except Exception as e:
                        logger.warning(f"Fallback model {model_name} failed: {e}")
                        continue
        
        # If all providers fail
        return "I'm sorry, but I'm currently unable to generate a response. Please check your API keys and network connection."
    
    def _get_provider_for_model(self, model_name: str) -> Optional[LLMProvider]:
        """Get provider instance for a specific model."""
        for provider_name, models in self.providers.items():
            if model_name in models:
                return models[model_name]
        return None

class ChatManager:
    """Manages chat conversations with context and history."""
    
    def __init__(self, max_history: Optional[int] = None):
        self.llm_manager = LLMManager()
        self.max_history = max_history or settings.MAX_CHAT_HISTORY
        self.conversation_history: List[ChatMessage] = []
        self.system_prompt = self._get_system_prompt()
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for the RAG assistant."""
        return """You are a helpful AI assistant with access to a multimodal document database. 
You can answer questions based on text content, images, tables, and other document elements.

When responding:
1. Use the provided context to answer questions accurately
2. If you reference specific information, mention the source document when possible
3. If the context doesn't contain relevant information, say so clearly
4. For questions about images, describe what you can see in the retrieved image content
5. For questions about tables or data, provide structured information when available
6. Be concise but comprehensive in your responses

Always prioritize accuracy over completeness - it's better to say you don't know than to make up information."""
    
    def add_message(self, role: str, content: str):
        """Add a message to the conversation history."""
        message = ChatMessage(role=role, content=content, timestamp=time.time())
        self.conversation_history.append(message)
        
        # Trim history if too long
        if len(self.conversation_history) > self.max_history:
            # Keep system message and trim from the middle
            system_messages = [msg for msg in self.conversation_history if msg.role == "system"]
            other_messages = [msg for msg in self.conversation_history if msg.role != "system"]
            
            # Keep recent messages
            recent_messages = other_messages[-self.max_history + len(system_messages):]
            self.conversation_history = system_messages + recent_messages
    
    def generate_response(self, 
                         user_query: str, 
                         context: str = "",
                         preferred_model: Optional[str] = None) -> str:
        """Generate a response to user query with optional context."""
        
        # Add context to system prompt if provided
        if context:
            context_prompt = f"{self.system_prompt}\n\nRelevant context from documents:\n{context}"
            context_message = ChatMessage(role="system", content=context_prompt)
        else:
            context_message = ChatMessage(role="system", content=self.system_prompt)
        
        # Prepare messages for LLM
        messages = [context_message]
        
        # Add recent conversation history
        recent_history = self.conversation_history[-10:]  # Last 10 messages
        messages.extend(recent_history)
        
        # Add current user query
        user_message = ChatMessage(role="user", content=user_query)
        messages.append(user_message)
        
        # Generate response
        response = self.llm_manager.generate_response(messages, preferred_model=preferred_model)
        
        # Add to conversation history
        self.add_message("user", user_query)
        self.add_message("assistant", response)
        
        return response
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def get_available_models(self) -> Dict[str, List[str]]:
        """Get available LLM models."""
        return self.llm_manager.get_available_models()

# Global chat manager
chat_manager = None

def get_chat_manager() -> ChatManager:
    """Get or create global chat manager."""
    global chat_manager
    if chat_manager is None:
        chat_manager = ChatManager()
    return chat_manager

if __name__ == "__main__":
    # Test LLM integration
    print("LLM Integration ready for testing")
    manager = LLMManager()
    print(f"Available models: {manager.get_available_models()}")
