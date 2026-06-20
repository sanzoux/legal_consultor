# legal_chunker/utils/__init__.py
"""
Utility modules for text processing.
"""

from .text_utils import normalize_text, strip_ocr_noise
from .footnote_utils import extract_footnotes, attach_footnotes
from .hierarchy_utils import (
    is_hierarchy_or_article_header,
    LIVRE_RE, TITRE_RE, CHAPITRE_RE, SECTION_RE,
    ARTICLE_HEADER_RE, ARTICLE_RANGE_HEADER_RE, RANGE_RE
)
from .reference_utils import extract_cross_references, ABROGATION_RE

# Add this import
from .zone_utils import split_zones  # You need to create this file

__all__ = [
    "normalize_text",
    "strip_ocr_noise",
    "extract_footnotes",
    "attach_footnotes",
    "is_hierarchy_or_article_header",
    "LIVRE_RE",
    "TITRE_RE",
    "CHAPITRE_RE",
    "SECTION_RE",
    "ARTICLE_HEADER_RE",
    "ARTICLE_RANGE_HEADER_RE",
    "RANGE_RE",
    "extract_cross_references",
    "ABROGATION_RE",
    "split_zones",  # Add this
]