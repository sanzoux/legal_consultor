# embedders/__init__.py
"""
Embedders package for RAG pipeline with remote Ollama support.
"""

from .base_embedder import BaseEmbedder
from .nomic_embedder import NomicEmbedder
from .qwen_embedder import QwenEmbedder

__all__ = [
    "BaseEmbedder",
    "NomicEmbedder",
    "QwenEmbedder",
]