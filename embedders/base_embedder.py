"""
Base embedder class with common functionality
"""
import ollama
import numpy as np
from typing import List, Union, Optional, Dict, Any
import time
from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Abstract base class for all embedders"""
    
    def __init__(self, model_name: str, default_batch_size: int = 10):
        self.model_name = model_name
        self.default_batch_size = default_batch_size
        
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Return model information"""
        pass
    
    def embed(
        self, 
        texts: Union[str, List[str]], 
        options: Optional[Dict[str, Any]] = None,
        return_numpy: bool = True
    ) -> Union[List[np.ndarray], List[List[float]]]:
        """
        Generate embeddings for texts
        
        Args:
            texts: Single text or list of texts
            options: Ollama options
            return_numpy: Return numpy arrays if True
        
        Returns:
            List of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            response = ollama.embed(
                model=self.model_name,
                input=texts,
                options=options or {}
            )
            
            embeddings = response['embeddings']
            
            if return_numpy:
                return [np.array(emb) for emb in embeddings]
            return embeddings
            
        except Exception as e:
            print(f"Error with {self.model_name}: {e}")
            raise
    
    def embed_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
        show_progress: bool = False,
        return_metadata: bool = False,
        options: Optional[Dict[str, Any]] = None
    ) -> Union[List[np.ndarray], Dict[str, Any]]:
        """
        Embed texts in batches
        
        Args:
            texts: List of texts
            batch_size: Number per batch
            show_progress: Show progress
            return_metadata: Include metadata
            options: Ollama options
        
        Returns:
            Embeddings with optional metadata
        """
        if batch_size is None:
            batch_size = self.default_batch_size
        
        all_embeddings = []
        total_time = 0
        failed_count = 0
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            
            if show_progress:
                current_batch = i // batch_size + 1
                total_batches = (len(texts) - 1) // batch_size + 1
                print(f"Processing batch {current_batch}/{total_batches}")
            
            start = time.time()
            try:
                response = ollama.embed(
                    model=self.model_name,
                    input=batch,
                    options=options or {}
                )
                elapsed = time.time() - start
                total_time += elapsed
                
                embeddings = [np.array(emb) for emb in response['embeddings']]
                all_embeddings.extend(embeddings)
                
            except Exception as e:
                failed_count += 1
                if show_progress:
                    print(f"  Failed batch: {e}")
                # Try individual texts
                for text in batch:
                    try:
                        response = ollama.embed(
                            model=self.model_name,
                            input=[text],
                            options=options or {}
                        )
                        all_embeddings.extend([np.array(emb) for emb in response['embeddings']])
                    except Exception as e2:
                        failed_count += 1
                        if show_progress:
                            print(f"    Failed individual text: {e2}")
        
        if return_metadata:
            return {
                'embeddings': all_embeddings,
                'dimension': len(all_embeddings[0]) if all_embeddings else 0,
                'num_texts': len(texts),
                'successful': len(all_embeddings),
                'failed': failed_count,
                'total_time': total_time,
                'avg_time_per_text': total_time / len(texts) if texts else 0,
                'batch_size': batch_size,
                'model': self.model_name
            }
        
        return all_embeddings
    
    def verify_normalization(self, texts: List[str]) -> Dict[str, Any]:
        """Verify that embeddings are normalized (unit length)"""
        embeddings = self.embed(texts, return_numpy=True)
        norms = [np.linalg.norm(emb) for emb in embeddings]
        
        return {
            'is_normalized': all(np.isclose(n, 1.0, atol=1e-5) for n in norms),
            'norm_stats': {
                'min': min(norms),
                'max': max(norms),
                'mean': np.mean(norms),
                'std': np.std(norms)
            }
        }