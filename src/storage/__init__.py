"""
Storage modules for the Multimodal RAG Chat System.
Handles vector storage and retrieval functionality.
"""

from src.storage.vector_store import get_vector_store_manager, VectorStoreManager

__all__ = [
    'get_vector_store_manager', 'VectorStoreManager'
]
