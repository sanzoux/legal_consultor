"""
Cross-reference extraction utilities.
"""

import re
from typing import Optional, List

CROSS_REF_RE = re.compile(r"\barticles?\s+(\d+(?:[.\-]\d+){0,3})", re.IGNORECASE)
ABROGATION_RE = re.compile(r"abrog", re.IGNORECASE)


def extract_cross_references(body: str, self_number: Optional[str]) -> List[str]:
    """Extract cross-references to other articles."""
    refs = []
    for m in CROSS_REF_RE.finditer(body):
        num = m.group(1)
        if num != self_number and num not in refs:
            refs.append(num)
    return refs