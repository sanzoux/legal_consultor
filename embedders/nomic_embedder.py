"""
Nomic embedder implementation
"""
from typing import Dict, Any, Union, List, Optional
import numpy as np
from .base_embedder import BaseEmbedder


class NomicEmbedder(BaseEmbedder):
    """Embedder for nomic-embed-text-v2-moe:latest"""
    
    def __init__(self):
        super().__init__(
            model_name='nomic-embed-text-v2-moe:latest',
            default_batch_size=50  # Nomic is smaller, can handle larger batches
        )
        self.model_size = '957 MB'
        self.dimension = 768  # Typical for nomic-embed-text-v2-moe
    
    def get_model_info(self) -> Dict[str, Any]:
        """Return model information"""
        return {
            'model_name': self.model_name,
            'model_size': self.model_size,
            'dimension': self.dimension,
            'default_batch_size': self.default_batch_size,
            'description': 'Nomic Embed Text v2 MoE - Fast, lightweight embedding model',
            'strengths': ['Speed', 'Low memory usage', 'Good for prototyping'],
            'use_cases': ['Quick embeddings', 'Development', 'Resource-constrained environments']
        }
    
    def embed_with_instructions(
        self,
        texts: Union[str, List[str]],
        is_query: bool = False,
        return_numpy: bool = True
    ) -> Union[List[np.ndarray], List[List[float]]]:
        """
        Embed with instruction prefixes for better retrieval
        
        Args:
            texts: Text or list of texts
            is_query: If True, add query instruction prefix
            return_numpy: Return numpy arrays if True
        
        Returns:
            List of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Add instruction prefixes for nomic model
        if is_query:
            prefixed_texts = [f"search_query: {text}" for text in texts]
        else:
            prefixed_texts = [f"search_document: {text}" for text in texts]
        
        return self.embed(prefixed_texts, return_numpy=return_numpy)


# Convenience function for direct use
def embed_with_nomic(
    texts: Union[str, List[str]],
    options: Optional[Dict[str, Any]] = None,
    return_numpy: bool = True
) -> Union[List[np.ndarray], List[List[float]]]:
    """
    Quick function to embed using Nomic
    
    Args:
        texts: Single text or list of texts
        options: Ollama options
        return_numpy: Return numpy arrays if True
    
    Returns:
        List of embeddings
    """
    embedder = NomicEmbedder()
    return embedder.embed(texts, options=options, return_numpy=return_numpy)


# Singleton instance for reuse
nomic_embedder = NomicEmbedder()