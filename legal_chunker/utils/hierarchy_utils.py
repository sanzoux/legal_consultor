"""
Legal hierarchy detection utilities.
"""

import re

# Hierarchy patterns
LIVRE_RE = re.compile(r"^#{0,2}\s*\*{0,2}\s*LIVRE\s+([A-ZÀ-Ÿ0-9].*?)\*{0,2}\s*$")
TITRE_RE = re.compile(r"^#{0,2}\s*\*{0,2}\s*TITRE\s+([A-ZÀ-Ÿ0-9].*?)\*{0,2}\s*$")
CHAPITRE_RE = re.compile(
    r"^#{0,2}\s*\*{0,2}\s*CHAPITRE\s+([A-ZÀ-Ÿ0-9].*?)\*{0,2}\s*(\[\d+\s*\])?\s*$"
)
SECTION_RE = re.compile(
    r"^#{0,2}\s*\*{0,2}\s*SECTION\s+([A-ZÀ-Ÿ0-9].*?)\*{0,2}\s*(\[\d+\s*\])?\s*$"
)
RANGE_RE = re.compile(r"^\(Articles?\s+.+?\)\s*$")

ARTICLE_RANGE_HEADER_RE = re.compile(
    r"^#{0,2}\s*\*{0,2}\s*Articles\s+(\d+)\s+[àa]\s+(\d+)\s*\*{0,2}\s*(\[\d+\s*\])?\s*$"
)
ARTICLE_HEADER_RE = re.compile(
    r"^#{0,2}\s*\*{0,2}\s*Article\s+(premier|\d+(?:\s*[.\-]\s*\d+){0,4})"
    r"\s*\*{0,2}\s*(\[\d+\s*\])?\s*$",
    re.IGNORECASE,
)


def is_hierarchy_or_article_header(line: str) -> bool:
    """Check if a line is a hierarchy marker or article header."""
    return bool(
        LIVRE_RE.match(line)
        or TITRE_RE.match(line)
        or CHAPITRE_RE.match(line)
        or SECTION_RE.match(line)
        or ARTICLE_RANGE_HEADER_RE.match(line)
        or ARTICLE_HEADER_RE.match(line)
    )