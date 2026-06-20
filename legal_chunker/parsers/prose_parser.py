"""
Prose chunker for non-article content (preface, commentary).
"""

import re
from typing import List

from ..models import Chunk


def chunk_prose(
    text: str,
    source: str,
    doc_title: str,
    target_words: int = 220,
    is_markdown: bool = False
) -> List[Chunk]:
    """
    Chunk prose text into semantic segments of approximately target_words.
    
    Used for preface and other non-article content.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[Chunk] = []
    buf: List[str] = []
    buf_words = 0
    idx = 0

    def flush():
        nonlocal buf, buf_words, idx
        if not buf:
            return
        body = "\n".join(buf).strip()
        idx += 1
        embedding_text = f"{doc_title} > Préface\n\n{body}"
        chunks.append(
            Chunk(
                chunk_id=f"{source}:preface-{idx}",
                source=source,
                doc_title=doc_title,
                article_label=f"Préface (partie {idx})",
                raw_text=body,
                embedding_text=embedding_text,
                word_count=len(body.split()),
                markdown_source=is_markdown,
            )
        )
        buf = []
        buf_words = 0

    for p in paragraphs:
        wc = len(p.split())
        if buf_words + wc > target_words and buf:
            flush()
        buf.append(p)
        buf_words += wc
    flush()
    return chunks