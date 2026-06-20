"""
Footnote extraction and attribution utilities.
"""

import re
from typing import Tuple, Dict, List, Optional

from .hierarchy_utils import is_hierarchy_or_article_header

FOOTNOTE_START_RE = re.compile(
    r"^\s*>?\s*\*{0,2}\s*(\d{1,3})\s*\*{0,2}\s*-\s*\*{0,2}\s*(\S.*)$"
)

MARKER_RE = re.compile(r"\[\s*(\d{1,3})\s*\]")


def extract_footnotes(text: str) -> Tuple[str, Dict[str, str]]:
    """
    Extract footnotes from text.
    
    Returns a tuple of (body_text, footnote_map) where footnote_map
    maps footnote numbers to their full text.
    """
    lines = text.split("\n")
    body_lines: List[str] = []
    footnotes: Dict[str, List[str]] = {}
    current_fn: Optional[str] = None

    for line in lines:
        structural = is_hierarchy_or_article_header(line)
        m = FOOTNOTE_START_RE.match(line) if not structural else None
        if m:
            current_fn = m.group(1)
            footnotes.setdefault(current_fn, []).append(m.group(2))
            continue
        if current_fn is not None:
            stripped = line.strip()
            if stripped == "" or structural:
                current_fn = None
            else:
                footnotes[current_fn].append(stripped)
                continue
        body_lines.append(line)

    footnote_map = {k: " ".join(v).strip() for k, v in footnotes.items()}
    return "\n".join(body_lines), footnote_map


def attach_footnotes(body: str, footnote_map: Dict[str, str]) -> List[str]:
    """Attach footnote references found in body text to their full text."""
    notes = []
    for m in MARKER_RE.finditer(body):
        n = m.group(1)
        if n in footnote_map and footnote_map[n] not in notes:
            notes.append(f"[{n}] {footnote_map[n]}")
    return notes