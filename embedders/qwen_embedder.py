# embedders/qwen_embedder.py
"""
Qwen embedder implementation using remote Ollama.
"""

import os
import time
import requests
from typing import List, Optional, Dict, Any
from tqdm import tqdm

import ollama

from .base_embedder import BaseEmbedder


class QwenEmbedder(BaseEmbedder):
    """Embedder using Qwen's embedding model via remote Ollama."""
    
    MODEL_NAME = os.getenv("QWEN_MODEL", "qwen3-embedding:latest")  # Use :latest
    DIMENSION = 4096
    
    def __init__(
        self,
        ollama_host: Optional[str] = None,
        ollama_port: Optional[int] = None,
        model: Optional[str] = None,
        batch_size: Optional[int] = None,
        show_progress: Optional[bool] = None,
        use_truncation: Optional[bool] = None,
        timeout: int = 120,
        max_retries: int = 3,
    ):
        """
        Initialize Qwen embedder.
        
        Args:
            ollama_host: Ollama server host (from .env if not provided)
            ollama_port: Ollama server port (from .env if not provided)
            model: Model name (overrides env)
            batch_size: Number of texts to embed in one batch
            show_progress: Show progress bar
            use_truncation: Truncate text if too long
            timeout: Timeout for API calls in seconds
            max_retries: Number of retries for failed embeddings
        """
        # Load from environment if not provided
        self.ollama_host = ollama_host or os.getenv("OLLAMA_HOST", "localhost")
        self.ollama_port = ollama_port or int(os.getenv("OLLAMA_PORT", "11434"))
        self._model = model or os.getenv("QWEN_MODEL", "qwen3-embedding:latest")
        self.batch_size = batch_size or int(os.getenv("BATCH_SIZE", "50"))
        self.show_progress = show_progress if show_progress is not None else os.getenv("SHOW_PROGRESS", "true").lower() == "true"
        self.use_truncation = use_truncation if use_truncation is not None else os.getenv("USE_TRUNCATION", "true").lower() == "true"
        self.timeout = timeout
        self.max_retries = max_retries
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
                
                if self._model in model_names:
                    print(f"✅ Qwen embedder initialized successfully")
                    print(f"   Ollama Server: {self.base_url}")
                    print(f"   Model: {self._model}")
                    
                    # Get embedding dimension
                    test_text = "test"
                    response = ollama.embeddings(model=self._model, prompt=test_text)
                    self._dimension = len(response["embedding"])
                    print(f"   Dimension: {self._dimension}")
                    return True
                else:
                    print(f"⚠️  Model {self._model} not found on server")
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
        return self._model
    
    def embed_text(self, text: str) -> Optional[List[float]]:
        """
        Embed a single text using Qwen with retries and timeout.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector or None if failed
        """
        if not text or not text.strip():
            return None
        
        text_len = len(text)
        if text_len > 5000:
            print(f"   ⏳ Embedding large text ({text_len} chars)...")
        
        for attempt in range(self.max_retries):
            try:
                # Truncate if too long and allowed
                if self.use_truncation and text_len > 8192:
                    text = text[:8192]
                    print(f"   ⚠️  Truncated to 8192 chars (attempt {attempt + 1})")
                
                # Use timeout
                response = ollama.embeddings(
                    model=self._model,
                    prompt=text,
                )
                
                if response and "embedding" in response:
                    if text_len > 5000:
                        print(f"   ✅ Embedded {text_len} chars successfully")
                    return response["embedding"]
                else:
                    print(f"   ⚠️  Invalid response for attempt {attempt + 1}")
                    
            except requests.exceptions.Timeout:
                print(f"   ⏰ Timeout on attempt {attempt + 1}/{self.max_retries}")
                if attempt < self.max_retries - 1:
                    wait_time = 5 * (attempt + 1)
                    print(f"   ⏳ Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
                else:
                    print(f"   ❌ All {self.max_retries} attempts timed out")
                    
            except Exception as e:
                error_msg = str(e)
                if "not found" in error_msg:
                    print(f"   ❌ Model not found: {self._model}")
                    print(f"   Available models on server:")
                    try:
                        response = requests.get(f"{self.base_url}/api/tags", timeout=5)
                        if response.status_code == 200:
                            models = response.json().get("models", [])
                            for m in models:
                                print(f"      - {m.get('name')}")
                    except:
                        pass
                    return None
                else:
                    print(f"   ❌ Error on attempt {attempt + 1}: {e}")
                    if attempt < self.max_retries - 1:
                        wait_time = 3 * (attempt + 1)
                        print(f"   ⏳ Waiting {wait_time}s before retry...")
                        time.sleep(wait_time)
                    else:
                        print(f"   ❌ All {self.max_retries} attempts failed")
        
        return None
    
    def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """
        Embed a batch of texts using Qwen with better progress tracking.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embeddings (or None for failed ones)
        """
        embeddings = []
        valid_texts = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
        
        if not valid_texts:
            return [None] * len(texts)
        
        print(f"   📊 Total chunks to embed: {len(valid_texts)}")
        print(f"   📏 Batch size: {self.batch_size}")
        
        # Process in batches
        total_batches = (len(valid_texts) + self.batch_size - 1) // self.batch_size
        iterator = range(0, len(valid_texts), self.batch_size)
        
        if self.show_progress:
            iterator = tqdm(iterator, desc=f"Embedding with Qwen", unit="batch", ncols=80)
        
        for i in iterator:
            batch_start_time = time.time()
            batch = valid_texts[i:i + self.batch_size]
            batch_texts = [t for _, t in batch]
            batch_indices = [idx for idx, _ in batch]
            
            if not self.show_progress:
                print(f"   📦 Batch {i//self.batch_size + 1}/{total_batches}")
            
            # Embed each text in the batch
            batch_embeddings = []
            for j, text in enumerate(batch_texts):
                if not self.show_progress:
                    print(f"      Text {j+1}/{len(batch_texts)}")
                
                embedding = self.embed_text(text)
                batch_embeddings.append(embedding)
                
                # Small delay to avoid rate limiting
                time.sleep(0.05)
            
            # Store embeddings at the correct positions
            for idx, emb in zip(batch_indices, batch_embeddings):
                while len(embeddings) <= idx:
                    embeddings.append(None)
                embeddings[idx] = emb
            
            batch_time = time.time() - batch_start_time
            if not self.show_progress:
                print(f"      ⏱️  Batch completed in {batch_time:.1f}s")
        
        # Fill any missing positions
        while len(embeddings) < len(texts):
            embeddings.append(None)
        
        # Show summary
        success_count = sum(1 for e in embeddings if e is not None)
        print(f"   ✅ Embedded {success_count}/{len(texts)} chunks successfully")
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        return self._dimension if self._dimension else self.DIMENSION
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model": self._model,
            "dimension": self.get_embedding_dimension(),
            "batch_size": self.batch_size,
            "provider": "Ollama",
            "server": f"{self.ollama_host}:{self.ollama_port}",
            "description": "Qwen3 Embedding - High quality multilingual embeddings",
            "connection_ok": self.check_connection(),
            "timeout": self.timeout,
            "max_retries": self.max_retries,
        }