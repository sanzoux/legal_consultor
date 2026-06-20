# legal_chunker/__init__.py
"""
Legal Code Chunker - Structure-aware chunking for French-language legal codes.
"""

from .chunker import chunk_legal_code, chunk_markdown_code, chunk_document
from .models import Chunk, build_breadcrumb

__version__ = "2.0.0"
__all__ = [
    "chunk_legal_code",
    "chunk_markdown_code", 
    "chunk_document",
    "Chunk",
    "build_breadcrumb",
]