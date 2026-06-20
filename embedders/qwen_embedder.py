"""
Qwen embedder implementation
"""
from typing import Dict, Any, Union, List, Optional
import numpy as np
from .base_embedder import BaseEmbedder


class QwenEmbedder(BaseEmbedder):
    """Embedder for qwen3-embedding:latest"""
    
    def __init__(self):
        super().__init__(
            model_name='qwen3-embedding:latest',
            default_batch_size=10  # Qwen is larger, use smaller batches
        )
        self.model_size = '4.7 GB'
        self.dimension = 1536  # Typical for Qwen3 embedding
    
    def get_model_info(self) -> Dict[str, Any]:
        """Return model information"""
        return {
            'model_name': self.model_name,
            'model_size': self.model_size,
            'dimension': self.dimension,
            'default_batch_size': self.default_batch_size,
            'description': 'Qwen3 Embedding - High-quality, powerful embedding model',
            'strengths': ['High quality', 'Better semantic understanding', 'Production-ready'],
            'use_cases': ['Production systems', 'High-accuracy retrieval', 'Complex semantic tasks']
        }
    
    def embed_with_instructions(
        self,
        texts: Union[str, List[str]],
        task_type: str = 'retrieval',
        return_numpy: bool = True
    ) -> Union[List[np.ndarray], List[List[float]]]:
        """
        Embed with task-specific instructions
        
        Args:
            texts: Text or list of texts
            task_type: 'retrieval', 'classification', 'clustering', 'similarity'
            return_numpy: Return numpy arrays if True
        
        Returns:
            List of embeddings
        """
        if isinstance(texts, str):
            text_list = [texts]
        else:
            text_list = texts
        
        # Add instruction prefixes for qwen model
        instruction_map = {
            'retrieval': 'Retrieve relevant documents: ',
            'classification': 'Classify the following: ',
            'clustering': 'Cluster the following: ',
            'similarity': 'Compute similarity for: '
        }
        
        instruction = instruction_map.get(task_type, '')
        prefixed_texts = [f"{instruction}{text}" for text in text_list]
        
        return self.embed(prefixed_texts, return_numpy=return_numpy)


# Convenience function for direct use
def embed_with_qwen(
    texts: Union[str, List[str]],
    options: Optional[Dict[str, Any]] = None,
    return_numpy: bool = True
) -> Union[List[np.ndarray], List[List[float]]]:
    """
    Quick function to embed using Qwen
    
    Args:
        texts: Single text or list of texts
        options: Ollama options
        return_numpy: Return numpy arrays if True
    
    Returns:
        List of embeddings
    """
    embedder = QwenEmbedder()
    return embedder.embed(texts, options=options, return_numpy=return_numpy)


# Singleton instance for reuse
qwen_embedder = QwenEmbedder()