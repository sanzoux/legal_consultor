# embedders/base_embedder.py
"""
Base interface for embedders.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any


class BaseEmbedder(ABC):
    """Abstract base class for all embedders."""
    
    @abstractmethod
    def embed_text(self, text: str) -> Optional[List[float]]:
        """
        Embed a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding, or None if failed
        """
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """
        Embed a batch of texts.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embeddings (or None for failed ones)
        """
        pass
    
    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of the embeddings.
        
        Returns:
            Dimension of the embedding vectors
        """
        pass
    
    @property
    @abstractmethod
    def model_name(self) -> str:
        """Get the name of the model being used."""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model."""
        pass
    
    @abstractmethod
    def check_connection(self) -> bool:
        """Check if the embedding service is available."""
        pass