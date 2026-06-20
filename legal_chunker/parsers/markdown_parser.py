"""
Markdown-specific parsing utilities.
"""

import re
from typing import Dict, List

from .article_parser import parse_articles
from .prose_parser import chunk_prose
from ..utils import extract_footnotes, split_zones


def is_markdown_heading(line: str) -> bool:
    """Check if a line is a markdown heading."""
    return bool(re.match(r"^#{1,6}\s+", line.strip()))


def get_markdown_level(line: str) -> int:
    """Get the heading level (1-6) from a markdown heading."""
    match = re.match(r"^(#{1,6})\s+", line.strip())
    if match:
        return len(match.group(1))
    return 0


def strip_markdown_heading(line: str) -> str:
    """Remove markdown heading markers, keeping the text."""
    return re.sub(r"^#{1,6}\s+", "", line.strip())


def convert_markdown_to_plaintext(markdown_text: str) -> str:
    """
    Convert markdown to plaintext while preserving structural elements.
    
    Handles:
    - Heading hierarchy
    - Links, bold, italic
    - Code blocks
    - Lists
    """
    lines = markdown_text.split("\n")
    converted_lines = []
    in_code_block = False
    
    for line in lines:
        # Skip code blocks
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        
        line = line.strip()
        
        # Markdown headings - keep text without # symbols
        if is_markdown_heading(line):
            heading_text = strip_markdown_heading(line)
            converted_lines.append(heading_text)
        else:
            # Remove inline markdown formatting
            # Links: [text](url) -> text
            line = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", line)
            # Bold/italic: **text** or __text__ -> text
            line = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
            line = re.sub(r"__([^_]+)__", r"\1", line)
            # Italic: *text* or _text_ -> text
            line = re.sub(r"\*([^*]+)\*", r"\1", line)
            line = re.sub(r"_([^_]+)_", r"\1", line)
            # Inline code: `text` -> text
            line = re.sub(r"`([^`]+)`", r"\1", line)
            # Lists: - item or * item -> item
            line = re.sub(r"^[\s]*[-*]\s+", "", line)
            line = re.sub(r"^[\s]*\d+\.\s+", "", line)
            
            converted_lines.append(line)
    
    return "\n".join(converted_lines)


def split_markdown_zones(markdown_text: str) -> Dict[str, str]:
    """
    Split markdown document into zones using heading hierarchy.
    
    Detects:
    - # PREFACE or ## PREFACE
    - # DAHIR or ## DAHIR
    - # CODE PENAL or ## CODE PENAL (start of code)
    - # TABLE DES MATIERES (end marker)
    """
    lines = markdown_text.split("\n")
    zones = {"preface": [], "dahir": [], "code": [], "toc": []}
    
    current_zone = "unknown"
    in_code_block = False
    
    for line in lines:
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        
        if is_markdown_heading(line):
            heading_text = strip_markdown_heading(line).strip().upper()
            
            if "PREFACE" in heading_text:
                current_zone = "preface"
                continue
            elif "DAHIR" in heading_text:
                current_zone = "dahir"
                continue
            elif "TABLE DES MATIERES" in heading_text:
                current_zone = "toc"
                break
            elif any(code_marker in heading_text for code_marker in 
                    ["CODE PENAL", "CODE CIVIL", "CODE DE COMMERCE", "CODE DE PROCEDURE"]):
                current_zone = "code"
                continue
        
        # Backward compatibility with non-markdown markers
        if "DAHIR N° 1-59-413" in line.upper():
            current_zone = "dahir"
            continue
        if "DISPOSITIONS PRELIMINAIRES" in line.upper():
            current_zone = "code"
            continue
        if "TABLE DES MATIERES" in line.upper():
            current_zone = "toc"
            break
        
        if current_zone in zones and current_zone != "unknown":
            zones[current_zone].append(line)
    
    return {zone: "\n".join(lines) for zone, lines in zones.items()}