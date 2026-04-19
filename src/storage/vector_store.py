"""
Vector store manager for multimodal RAG system.
Supports both ChromaDB and FAISS for vector storage and retrieval.
"""

import os
import logging
import hashlib
import pickle
from typing import List, Dict, Optional, Union
from pathlib import Path
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import threading

from src.core.config import settings, EMBEDDING_MODELS

# Configure logging
logger = logging.getLogger(__name__)

class VectorStore:
    """Abstract base class for vector stores."""

    def __init__(self, collection_name: str = "default"):
        self.collection_name = collection_name
        self.embedding_model = None
        self._lock = threading.Lock()

    def add_documents(self, documents: List[Dict], embeddings: Optional[List[List[float]]] = None):
        raise NotImplementedError

    def search(self, query: str, k: int = 5, filter_dict: Optional[Dict] = None) -> List[Dict]:
        raise NotImplementedError

    def delete_collection(self):
        raise NotImplementedError

    def get_collection_stats(self) -> Dict:
        raise NotImplementedError


class ChromaVectorStore(VectorStore):
    """ChromaDB-based vector store implementation."""

    def __init__(self, collection_name: str = "multimodal_rag", persist_directory: Optional[str] = None):
        super().__init__(collection_name)
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self.persist_directory = persist_directory or settings.CHROMA_PERSIST_DIRECTORY
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

            # Init Chroma client
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=ChromaSettings(anonymized_telemetry=False)
            )

            # Robust collection initialization
            self.collection = self._get_or_create_collection_safe(collection_name)

            logger.info(f"ChromaDB initialized with collection: {collection_name}")

        except ImportError:
            logger.error("ChromaDB not available. Install with: pip install chromadb")
            raise

    def _get_or_create_collection_safe(self, collection_name: str):
        """Safely get or create collection, handling stale references."""
        try:
            # Try to get existing collection first
            collection = self.client.get_collection(name=collection_name)
            # Test if collection is accessible
            collection.count()
            return collection
        except Exception as e:
            logger.warning(f"Could not access existing collection {collection_name}: {e}")
            
            # Clear all collections and start fresh to avoid UUID conflicts
            try:
                # List all collections and delete them
                collections = self.client.list_collections()
                for coll in collections:
                    try:
                        self.client.delete_collection(name=coll.name)
                        logger.info(f"Deleted collection: {coll.name}")
                    except Exception:
                        pass
            except Exception:
                pass  # Ignore errors during cleanup
            
            # Create new collection with fresh state
            try:
                collection = self.client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info(f"Created fresh collection: {collection_name}")
                return collection
            except Exception as create_error:
                logger.error(f"Failed to create collection {collection_name}: {create_error}")
                # Final fallback - use get_or_create
                return self.client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )

    def add_documents(self, documents: List[Dict], embeddings: Optional[List[List[float]]] = None):
        """Add documents to ChromaDB collection."""
        with self._lock:
            try:
                if not documents:
                    return

                # Ensure collection is still accessible
                try:
                    self.collection.count()
                except Exception as e:
                    logger.warning(f"Collection became inaccessible, reinitializing: {e}")
                    self.collection = self._get_or_create_collection_safe(self.collection_name)

                ids, texts, metadatas = [], [], []

                for i, doc in enumerate(documents):
                    doc_id = doc.get('id') or self._generate_doc_id(doc, i)
                    ids.append(doc_id)

                    # Guarantee content exists
                    content = str(doc.get('content') or "").strip()
                    if not content:
                        # fallback to metadata dump
                        content = "[No textual content extracted]"
                    texts.append(content)

                    metadata = {
                        'source': doc.get('source', ''),
                        'page': doc.get('page', 1),
                        'content_type': doc.get('content_type', 'text'),
                        'token_count': doc.get('token_count', 0)
                    }

                    if 'metadata' in doc and isinstance(doc['metadata'], dict):
                        for key, value in doc['metadata'].items():
                            if isinstance(value, (str, int, float, bool)):
                                metadata[f"meta_{key}"] = value

                    metadatas.append(metadata)

                # Check for duplicate IDs and make them unique
                unique_ids = []
                seen_ids = set()
                for i, doc_id in enumerate(ids):
                    if doc_id in seen_ids:
                        # Generate a new unique ID
                        import uuid
                        unique_id = f"{doc_id}_{uuid.uuid4().hex[:8]}"
                        unique_ids.append(unique_id)
                        logger.warning(f"Duplicate ID detected: {doc_id}, using unique ID: {unique_id}")
                    else:
                        unique_ids.append(doc_id)
                        seen_ids.add(doc_id)
                
                # Try adding documents with retry on collection errors
                max_retries = 2
                for attempt in range(max_retries):
                    try:
                        if embeddings:
                            self.collection.add(
                                ids=unique_ids, documents=texts, metadatas=metadatas, embeddings=embeddings
                            )
                        else:
                            self.collection.add(
                                ids=unique_ids, documents=texts, metadatas=metadatas
                            )
                        break  # Success, exit retry loop
                    except Exception as add_error:
                        if attempt < max_retries - 1:  # Not the last attempt
                            logger.warning(f"Add operation failed (attempt {attempt + 1}), reinitializing collection: {add_error}")
                            self.collection = self._get_or_create_collection_safe(self.collection_name)
                        else:
                            raise add_error  # Last attempt failed, re-raise

                logger.info(f"Added {len(documents)} documents to ChromaDB")

            except Exception as e:
                logger.error(f"Error adding documents to ChromaDB: {str(e)}")
                raise

    def search(self, query: str, k: int = 5, filter_dict: Optional[Dict] = None) -> List[Dict]:
        try:
            # Ensure collection is accessible before searching
            try:
                self.collection.count()
            except Exception as e:
                logger.warning(f"Collection became inaccessible during search, reinitializing: {e}")
                self.collection = self._get_or_create_collection_safe(self.collection_name)
                # If collection is empty after reinit, return empty results
                if self.collection.count() == 0:
                    return []

            where_clause = {}
            if filter_dict:
                for key, value in filter_dict.items():
                    where_clause[key] = value

            results = self.collection.query(
                query_texts=[query],
                n_results=k,
                where=where_clause if where_clause else None
            )

            formatted = []
            if results.get("documents") and results["documents"][0]:
                for i in range(len(results["documents"][0])):
                    formatted.append({
                        "id": results["ids"][0][i],
                        "content": results["documents"][0][i],
                        "score": 1 - results["distances"][0][i],
                        "metadata": results["metadatas"][0][i]
                    })
            return formatted
        except Exception as e:
            logger.error(f"Error searching ChromaDB: {str(e)}")
            return []

    def delete_collection(self):
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self._get_or_create_collection_safe(self.collection_name)
            logger.info(f"Deleted and recreated ChromaDB collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Error deleting ChromaDB collection: {str(e)}")
            # Try to reinitialize collection anyway
            try:
                self.collection = self._get_or_create_collection_safe(self.collection_name)
            except Exception as reinit_error:
                logger.error(f"Failed to reinitialize collection: {reinit_error}")

    def get_collection_stats(self) -> Dict:
        try:
            count = self.collection.count()
            return {
                "total_documents": count,
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory
            }
        except Exception as e:
            logger.error(f"Error getting ChromaDB stats: {str(e)}")
            return {}

    def _generate_doc_id(self, doc: Dict, index: int = 0) -> str:
        import uuid
        import time
        # Include more unique identifiers to prevent collisions
        content = f"{doc.get('source','')}{doc.get('page',1)}{doc.get('content_type','')}{index}{time.time()}{uuid.uuid4()}"
        return hashlib.md5(content.encode()).hexdigest()


class FAISSVectorStore(VectorStore):
    """FAISS-based vector store implementation."""

    def __init__(self, collection_name: str = "multimodal_rag", index_path: Optional[str] = None):
        super().__init__(collection_name)
        import faiss

        self.index_path = Path(index_path or settings.FAISS_INDEX_PATH)
        self.index_path.mkdir(parents=True, exist_ok=True)

        self.index_file = self.index_path / f"{collection_name}.index"
        self.metadata_file = self.index_path / f"{collection_name}_metadata.pkl"

        # Embedding model
        self.embedding_model = SentenceTransformer(settings.DEFAULT_EMBEDDING_MODEL)
        self.embedding_dim = EMBEDDING_MODELS[settings.DEFAULT_EMBEDDING_MODEL]['dimensions']

        if self.index_file.exists():
            self.index = faiss.read_index(str(self.index_file))
            with open(self.metadata_file, "rb") as f:
                self.metadata = pickle.load(f)
        else:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.metadata = []

        logger.info(f"FAISS initialized with {self.index.ntotal} docs")

    def add_documents(self, documents: List[Dict], embeddings: Optional[List[List[float]]] = None):
        with self._lock:
            try:
                if not documents:
                    return

                texts = [str(doc.get("content") or "").strip() or "[No textual content]" for doc in documents]
                if embeddings is None:
                    embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)

                embeddings = np.array(embeddings, dtype=np.float32)
                import faiss
                faiss.normalize_L2(embeddings)

                self.index.add(embeddings)

                for i, (doc, text) in enumerate(zip(documents, texts)):
                    self.metadata.append({
                        "id": doc.get("id") or self._generate_doc_id(doc, i),
                        "source": doc.get("source", ""),
                        "page": doc.get("page", 1),
                        "content_type": doc.get("content_type", "text"),
                        "content": text,
                        "token_count": doc.get("token_count", 0),
                        "metadata": doc.get("metadata", {})
                    })

                self._save_index()
                logger.info(f"Added {len(documents)} docs to FAISS")
            except Exception as e:
                logger.error(f"Error adding docs to FAISS: {str(e)}")
                raise

    def search(self, query: str, k: int = 5, filter_dict: Optional[Dict] = None) -> List[Dict]:
        import faiss
        if self.index.ntotal == 0:
            return []

        query_emb = self.embedding_model.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(query_emb)

        scores, indices = self.index.search(query_emb, min(k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx]

            # Apply filter
            if filter_dict and any(meta.get(k) != v for k, v in filter_dict.items()):
                continue

            results.append({
                "id": meta["id"],
                "content": meta["content"],
                "score": float(score),
                "metadata": {
                    "source": meta["source"],
                    "page": meta["page"],
                    "content_type": meta["content_type"],
                    "token_count": meta["token_count"],
                    **meta.get("metadata", {})
                }
            })
        return results[:k]

    def delete_collection(self):
        if self.index_file.exists():
            self.index_file.unlink()
        if self.metadata_file.exists():
            self.metadata_file.unlink()
        import faiss
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.metadata = []
        logger.info(f"Deleted FAISS collection: {self.collection_name}")

    def get_collection_stats(self) -> Dict:
        return {
            "total_documents": self.index.ntotal,
            "collection_name": self.collection_name,
            "index_path": str(self.index_path),
            "embedding_model": settings.DEFAULT_EMBEDDING_MODEL,
            "embedding_dim": self.embedding_dim
        }

    def _save_index(self):
        import faiss
        faiss.write_index(self.index, str(self.index_file))
        with open(self.metadata_file, "wb") as f:
            pickle.dump(self.metadata, f)

    def _generate_doc_id(self, doc: Dict, index: int = 0) -> str:
        import uuid
        import time
        # Include more unique identifiers to prevent collisions
        content = f"{doc.get('source','')}{doc.get('page',1)}{doc.get('content_type','')}{index}{time.time()}{uuid.uuid4()}"
        return hashlib.md5(content.encode()).hexdigest()


class VectorStoreManager:
    """Manager for vector store operations."""

    def __init__(self, store_type: str = None, collection_name: str = "multimodal_rag"):
        self.store_type = store_type or settings.VECTOR_STORE_TYPE
        self.collection_name = collection_name

        if self.store_type.lower() == "chroma":
            self.store = ChromaVectorStore(collection_name)
        elif self.store_type.lower() == "faiss":
            self.store = FAISSVectorStore(collection_name)
        else:
            raise ValueError(f"Unsupported vector store type: {self.store_type}")

        logger.info(f"Vector store manager initialized with {self.store_type}")

    def _reinitialize_store(self):
        if self.store_type.lower() == "chroma":
            self.store = ChromaVectorStore(self.collection_name)
        elif self.store_type.lower() == "faiss":
            self.store = FAISSVectorStore(self.collection_name)

    def add_dataframe(self, df: pd.DataFrame):
        if df.empty:
            logger.warning("Empty DataFrame provided to vector store")
            return

        docs = []
        for _, row in df.iterrows():
            docs.append({
                "source": row.get("source", ""),
                "page": row.get("page", 1),
                "content_type": row.get("content_type", "text"),
                "content": str(row.get("content") or "").strip(),
                "token_count": row.get("token_count", 0),
                "metadata": row.get("metadata", {})
            })

        self.store.add_documents(docs)
        logger.info(f"Added {len(docs)} documents from DataFrame")

    def search_by_content_type(self, query: str, content_type: str, k: int = 5) -> List[Dict]:
        return self.store.search(query, k=k, filter_dict={"content_type": content_type})

    def search_mixed(self, query: str, k: int = 5) -> Dict[str, List[Dict]]:
        results = {
            "text": self.search_by_content_type(query, "text", k) + self.search_by_content_type(query, "text_only", k),
            "image": self.search_by_content_type(query, "image", k),
            "table_summary": self.search_by_content_type(query, "table_summary", k),
            "table_data": self.search_by_content_type(query, "table_data", k),
        }
        return {k: v for k, v in results.items() if v}

    def get_stats(self) -> Dict:
        return self.store.get_collection_stats()

    def clear_collection(self):
        self.store.delete_collection()
        self._reinitialize_store()


# Global singleton
vector_store_manager = None

def get_vector_store_manager(collection_name: str = "multimodal_rag") -> VectorStoreManager:
    global vector_store_manager
    if vector_store_manager is None:
        vector_store_manager = VectorStoreManager(collection_name=collection_name)
    return vector_store_manager


if __name__ == "__main__":
    print("Vector Store Manager ready")
    print(f"Default store type: {settings.VECTOR_STORE_TYPE}")
