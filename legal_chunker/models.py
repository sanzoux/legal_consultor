"""
Data models for legal code chunks.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List


@dataclass
class Chunk:
    """Represents a chunk of legal text with full hierarchical context."""
    
    chunk_id: str
    source: str  # "preface" | "dahir_approbation" | "code"
    doc_title: str
    livre: Optional[str] = None
    titre: Optional[str] = None
    chapitre: Optional[str] = None
    section: Optional[str] = None
    article_number: Optional[str] = None
    article_label: Optional[str] = None
    raw_text: str = ""
    embedding_text: str = ""
    notes: List[str] = field(default_factory=list)
    cross_references: List[str] = field(default_factory=list)
    is_abrogated: bool = False
    word_count: int = 0
    markdown_source: bool = False

    def to_dict(self):
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


def build_breadcrumb(doc_title: str, livre: str, titre: str, chapitre: str, section: str) -> str:
    """Build a hierarchical breadcrumb string from document sections."""
    parts = [doc_title]
    for p in (livre, titre, chapitre, section):
        if p:
            parts.append(p)
    return " > ".join(parts)