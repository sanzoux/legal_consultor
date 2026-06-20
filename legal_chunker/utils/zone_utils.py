# legal_chunker/utils/zone_utils.py
"""
Document zoning utilities for splitting text into logical sections.
"""

import re
from typing import Dict

# Zone detection patterns
PREFACE_END_RE = re.compile(r"DAHIR\s+N[°o]\s*1-59-413", re.IGNORECASE)
CODE_BODY_START_RE = re.compile(r"DISPOSITIONS\s+PRELIMINAIRES", re.IGNORECASE)
TOC_START_RE = re.compile(r"TABLE\s+DES\s+MATIERES", re.IGNORECASE)


def split_zones(text: str) -> Dict[str, str]:
    """
    Split plain text document into zones: preface, dahir, code.
    
    Args:
        text: Raw document text
        
    Returns:
        Dictionary with 'preface', 'dahir', and 'code' keys
    """
    preface_end = PREFACE_END_RE.search(text)
    code_start = CODE_BODY_START_RE.search(text)
    toc_start = TOC_START_RE.search(text)

    preface = text[:preface_end.start()] if preface_end else ""
    dahir = (
        text[preface_end.start(): code_start.start()]
        if (preface_end and code_start)
        else ""
    )
    code_end = toc_start.start() if toc_start else len(text)
    code = text[code_start.start(): code_end] if code_start else text

    return {"preface": preface, "dahir": dahir, "code": code}