# legal_chunker/chunker.py
"""
Main orchestration for legal code chunking.
"""

import re
from typing import List, Dict

from .models import Chunk
from .utils import normalize_text, strip_ocr_noise, extract_footnotes, split_zones
from .parsers import parse_articles, chunk_prose
from .parsers.markdown_parser import (
    convert_markdown_to_plaintext,
    split_markdown_zones,
    is_markdown_heading,
)


def chunk_legal_code(raw_text: str, doc_title: str = "Code Pénal Marocain") -> List[Chunk]:
    """Chunk a plain text legal code."""
    text = normalize_text(raw_text)
    text = strip_ocr_noise(text)
    zones = split_zones(text)

    all_chunks: List[Chunk] = []

    if zones["preface"]:
        clean_preface, _ = extract_footnotes(zones["preface"])
        all_chunks.extend(chunk_prose(clean_preface, "preface", doc_title))

    if zones["dahir"]:
        clean_dahir, fn_dahir = extract_footnotes(zones["dahir"])
        all_chunks.extend(
            parse_articles(clean_dahir, "dahir_approbation", doc_title, fn_dahir)
        )

    if zones["code"]:
        clean_code, fn_code = extract_footnotes(zones["code"])
        all_chunks.extend(parse_articles(clean_code, "code", doc_title, fn_code))

    return all_chunks


def chunk_markdown_code(
    markdown_text: str,
    doc_title: str = "Code Pénal Marocain"
) -> List[Chunk]:
    """Chunk a markdown-formatted legal code."""
    plaintext = convert_markdown_to_plaintext(markdown_text)
    zones = split_markdown_zones(markdown_text)
    plaintext_zones = split_zones(plaintext)
    
    all_chunks: List[Chunk] = []
    
    if zones["preface"] or plaintext_zones["preface"]:
        text_to_use = zones["preface"] if zones["preface"] else plaintext_zones["preface"]
        clean_text, _ = extract_footnotes(text_to_use)
        all_chunks.extend(chunk_prose(clean_text, "preface", doc_title, is_markdown=True))
    
    if zones["dahir"] or plaintext_zones["dahir"]:
        text_to_use = zones["dahir"] if zones["dahir"] else plaintext_zones["dahir"]
        clean_text, fn_dahir = extract_footnotes(text_to_use)
        all_chunks.extend(
            parse_articles(
                clean_text, "dahir_approbation", doc_title, fn_dahir,
                is_markdown=True
            )
        )
    
    if zones["code"] or plaintext_zones["code"]:
        text_to_use = zones["code"] if zones["code"] else plaintext_zones["code"]
        clean_text, fn_code = extract_footnotes(text_to_use)
        all_chunks.extend(
            parse_articles(
                clean_text, "code", doc_title, fn_code,
                is_markdown=True
            )
        )
    
    return all_chunks


def detect_format(text: str) -> str:
    """
    Detect whether the input is markdown or plain text.
    
    Returns:
        "markdown" or "plaintext"
    """
    lines = text.split("\n")[:50]
    
    markdown_indicators = 0
    total_lines = 0
    
    for line in lines:
        if line.strip():
            total_lines += 1
            if is_markdown_heading(line):
                markdown_indicators += 1
            if re.search(r"\[([^\]]+)\]\([^\)]+\)", line):
                markdown_indicators += 1
            if re.search(r"\*\*[^*]+\*\*|__[^_]+__", line):
                markdown_indicators += 1
            if re.search(r"`[^`]+`", line):
                markdown_indicators += 1
    
    if total_lines > 0 and markdown_indicators / total_lines > 0.1:
        return "markdown"
    return "plaintext"


def chunk_document(
    text: str,
    doc_title: str = "Code Pénal Marocain",
    format_type: str = "auto"
) -> List[Chunk]:
    """
    Universal chunking function that auto-detects format.
    
    This is the recommended entry point for RAG pipelines.
    
    Args:
        text: Document text (plaintext or markdown)
        doc_title: Document title
        format_type: "auto", "plaintext", or "markdown"
    
    Returns:
        List of Chunk objects
    
    Example:
        >>> chunks = chunk_document(document_text, "Code Pénal Marocain")
        >>> # or
        >>> chunks = chunk_document(markdown_text, "Code Civil", "markdown")
    """
    if format_type == "auto":
        format_type = detect_format(text)
    
    if format_type == "markdown":
        return chunk_markdown_code(text, doc_title)
    else:
        return chunk_legal_code(text, doc_title)