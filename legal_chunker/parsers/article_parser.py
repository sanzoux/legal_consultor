"""
Article-level parser with state machine over legal hierarchy.
"""

import re
from typing import List, Dict, Optional

from ..models import Chunk, build_breadcrumb
from ..utils import (
    LIVRE_RE, TITRE_RE, CHAPITRE_RE, SECTION_RE,
    ARTICLE_HEADER_RE, ARTICLE_RANGE_HEADER_RE, RANGE_RE,
    attach_footnotes, extract_cross_references, ABROGATION_RE
)


def parse_articles(
    zone_text: str,
    source: str,
    doc_title: str,
    footnote_map: Dict[str, str],
    is_markdown: bool = False
) -> List[Chunk]:
    """
    Parse a zone of text into article chunks.
    
    Uses a state machine to track hierarchy levels and article boundaries.
    """
    chunks: List[Chunk] = []
    livre = titre = chapitre = section = None
    cur_number = None
    cur_label = None
    buffer: List[str] = []

    def flush():
        """Flush the current article buffer into a chunk."""
        nonlocal cur_number, cur_label, buffer
        if cur_number is None:
            buffer = []
            return
        body = re.sub(r"\n{2,}", "\n\n", "\n".join(buffer)).strip()
        if not body:
            buffer = []
            return
        
        notes = attach_footnotes(body, footnote_map)
        refs = extract_cross_references(body, cur_number)
        abrogated = bool(ABROGATION_RE.search(body[:300])) or any(
            ABROGATION_RE.search(n) for n in notes
        )
        breadcrumb = build_breadcrumb(doc_title, livre, titre, chapitre, section)
        embedding_text = f"{breadcrumb}\n{cur_label}\n\n{body}"
        if notes:
            embedding_text += "\n\nNotes (amendements / renvois):\n" + "\n".join(
                f"- {n}" for n in notes
            )
        
        chunks.append(
            Chunk(
                chunk_id=f"{source}:art-{cur_number}",
                source=source,
                doc_title=doc_title,
                livre=livre,
                titre=titre,
                chapitre=chapitre,
                section=section,
                article_number=cur_number,
                article_label=cur_label,
                raw_text=body,
                embedding_text=embedding_text,
                notes=notes,
                cross_references=refs,
                is_abrogated=abrogated,
                word_count=len(body.split()),
                markdown_source=is_markdown,
            )
        )
        buffer = []

    # State machine over lines
    for line in zone_text.split("\n"):
        if RANGE_RE.match(line.strip()):
            continue

        # Check for hierarchy markers
        m = LIVRE_RE.match(line)
        if m:
            flush()
            livre, titre, chapitre, section = "Livre " + m.group(1).strip(), None, None, None
            cur_number = cur_label = None
            continue

        m = TITRE_RE.match(line)
        if m:
            flush()
            titre, chapitre, section = "Titre " + m.group(1).strip(), None, None
            cur_number = cur_label = None
            continue

        m = CHAPITRE_RE.match(line)
        if m:
            flush()
            chapitre, section = "Chapitre " + m.group(1).strip(), None
            cur_number = cur_label = None
            continue

        m = SECTION_RE.match(line)
        if m:
            flush()
            section = "Section " + m.group(1).strip()
            cur_number = cur_label = None
            continue

        # Check for article headers
        m = ARTICLE_RANGE_HEADER_RE.match(line)
        if m:
            flush()
            cur_number = f"{m.group(1)}-{m.group(2)}"
            cur_label = f"Articles {m.group(1)} à {m.group(2)}"
            continue

        m = ARTICLE_HEADER_RE.match(line)
        if m:
            flush()
            cur_number = re.sub(r"\s+", "", m.group(1))
            cur_label = f"Article {m.group(1).strip()}"
            continue

        buffer.append(line)

    flush()
    return chunks