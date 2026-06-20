# embedders/nomic_embedder.py
"""
Nomic embedder implementation using remote Ollama.
"""

import os
import time
import requests
from typing import List, Optional, Dict, Any
from tqdm import tqdm

import ollama

from .base_embedder import BaseEmbedder


class NomicEmbedder(BaseEmbedder):
    """Embedder using Nomic's embedding model via remote Ollama."""
    
    MODEL_NAME = os.getenv("NOMIC_MODEL", "nomic-embed-text-v2-moe:latest")
    DIMENSION = 768
    
    def __init__(
        self,
        ollama_host: Optional[str] = None,
        ollama_port: Optional[int] = None,
        batch_size: Optional[int] = None,
        show_progress: Optional[bool] = None,
        use_truncation: Optional[bool] = None,
        timeout: int = 120,
    ):
        """
        Initialize Nomic embedder.
        
        Args:
            ollama_host: Ollama server host (from .env if not provided)
            ollama_port: Ollama server port (from .env if not provided)
            batch_size: Number of texts to embed in one batch
            show_progress: Show progress bar
            use_truncation: Truncate text if too long
            timeout: Timeout for API calls in seconds
        """
        # Load from environment if not provided
        self.ollama_host = ollama_host or os.getenv("OLLAMA_HOST", "localhost")
        self.ollama_port = ollama_port or int(os.getenv("OLLAMA_PORT", "11434"))
        self.batch_size = batch_size or int(os.getenv("BATCH_SIZE", "50"))
        self.show_progress = show_progress if show_progress is not None else os.getenv("SHOW_PROGRESS", "true").lower() == "true"
        self.use_truncation = use_truncation if use_truncation is not None else os.getenv("USE_TRUNCATION", "true").lower() == "true"
        self.timeout = timeout
        self._dimension = None
        self.base_url = f"http://{self.ollama_host}:{self.ollama_port}"
        
        # Configure ollama client to use remote server
        self._configure_ollama_client()
        
        # Verify model availability
        self._verify_model()
    
    def _configure_ollama_client(self):
        """Configure the ollama client for remote server."""
        os.environ["OLLAMA_HOST"] = f"{self.ollama_host}:{self.ollama_port}"
    
    def _verify_model(self):
        """Verify that the model is available in Ollama."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name") for m in models]
                
                if self.MODEL_NAME in model_names:
                    print(f"✅ Nomic embedder initialized successfully")
                    print(f"   Ollama Server: {self.base_url}")
                    print(f"   Model: {self.MODEL_NAME}")
                    
                    # Get embedding dimension
                    test_text = "test"
                    response = ollama.embeddings(model=self.MODEL_NAME, prompt=test_text)
                    self._dimension = len(response["embedding"])
                    print(f"   Dimension: {self._dimension}")
                    return True
                else:
                    print(f"⚠️  Model {self.MODEL_NAME} not found on server")
                    print(f"   Available models: {', '.join(model_names[:5])}")
                    self._dimension = self.DIMENSION
                    return False
            else:
                print(f"⚠️  Cannot reach Ollama server at {self.base_url}")
                self._dimension = self.DIMENSION
                return False
                
        except requests.exceptions.ConnectionError:
            print(f"⚠️  Cannot connect to Ollama server at {self.base_url}")
            print(f"   Make sure Ollama is running on {self.ollama_host}:{self.ollama_port}")
            self._dimension = self.DIMENSION
            return False
        except Exception as e:
            print(f"⚠️  Error verifying model: {e}")
            self._dimension = self.DIMENSION
            return False
    
    def check_connection(self) -> bool:
        """Check if Ollama server is accessible."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            return response.status_code == 200
        except:
            return False
    
    @property
    def model_name(self) -> str:
        return self.MODEL_NAME
    
    def embed_text(self, text: str) -> Optional[List[float]]:
        """
        Embed a single text using Nomic.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector or None if failed
        """
        if not text or not text.strip():
            return None
            
        try:
            if self.use_truncation and len(text) > 8192:
                text = text[:8192]
            
            response = ollama.embeddings(
                model=self.MODEL_NAME,
                prompt=text,
            )
            return response["embedding"]
        except Exception as e:
            print(f"❌ Error embedding text with Nomic: {e}")
            return None
    
    def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Embed a batch of texts using Nomic."""
        embeddings = []
        valid_texts = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
        
        if not valid_texts:
            return [None] * len(texts)
        
        iterator = range(0, len(valid_texts), self.batch_size)
        if self.show_progress:
            iterator = tqdm(iterator, desc=f"Embedding with Nomic", unit="batch")
        
        for i in iterator:
            batch = valid_texts[i:i + self.batch_size]
            batch_texts = [t for _, t in batch]
            batch_indices = [idx for idx, _ in batch]
            
            batch_embeddings = []
            for text in batch_texts:
                embedding = self.embed_text(text)
                batch_embeddings.append(embedding)
                time.sleep(0.01)
            
            for idx, emb in zip(batch_indices, batch_embeddings):
                while len(embeddings) <= idx:
                    embeddings.append(None)
                embeddings[idx] = emb
        
        while len(embeddings) < len(texts):
            embeddings.append(None)
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        return self._dimension if self._dimension else self.DIMENSION
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model": self.MODEL_NAME,
            "dimension": self.get_embedding_dimension(),
            "batch_size": self.batch_size,
            "provider": "Ollama",
            "server": f"{self.ollama_host}:{self.ollama_port}",
            "description": "Nomic Embed Text v2 - Optimized for semantic search",
            "connection_ok": self.check_connection(),
        }