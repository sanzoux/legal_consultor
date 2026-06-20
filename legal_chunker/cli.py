"""
Command-line interface for legal code chunker.
"""

import argparse
import json
from pathlib import Path
from typing import Dict

from .chunker import chunk_legal_code, chunk_markdown_code
from .parsers.markdown_parser import is_markdown_heading
from .demo_data import DEMO_TEXT


def detect_format(text: str) -> str:
    """
    Detect whether the input is markdown or plain text.
    
    Heuristics:
    - Contains markdown headings (#, ##, ###)
    - Contains markdown links [text](url)
    - Contains bold/italic formatting (**text**, __text__)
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


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Chunk a consolidated French-language legal code. Supports both plain text and markdown."
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to extracted text or markdown file. If omitted, runs the built-in demo snippet.",
    )
    parser.add_argument("-o", "--output", default="chunks.jsonl")
    parser.add_argument("-t", "--title", default="Code Pénal Marocain")
    parser.add_argument(
        "-f", "--format",
        choices=["auto", "plaintext", "markdown"],
        default="auto",
        help="Input format. 'auto' detects automatically."
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Force run the built-in demo even if an input file is specified."
    )
    args = parser.parse_args()

    # Determine input source
    if args.demo or not args.input:
        raw = DEMO_TEXT
        print("Running built-in demo...")
    else:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Error: File '{args.input}' not found.")
            return
        
        with open(input_path, "r", encoding="utf-8") as f:
            raw = f.read()
        print(f"Read {len(raw)} characters from {args.input}")

    # Detect or use specified format
    if args.format == "auto":
        file_format = detect_format(raw)
    else:
        file_format = args.format
    
    print(f"Processing as: {file_format}")
    print("-" * 50)
    
    # Chunk accordingly
    if file_format == "markdown":
        chunks = chunk_markdown_code(raw, args.title)
    else:
        chunks = chunk_legal_code(raw, args.title)

    # Write output
    output_path = Path(args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    # Print summary
    print(f"\n✅ Wrote {len(chunks)} chunks to {args.output}")
    
    # Source breakdown
    by_source: Dict[str, int] = {}
    for c in chunks:
        by_source[c.source] = by_source.get(c.source, 0) + 1
    print("\n📊 Chunk breakdown by source:")
    for s, n in by_source.items():
        print(f"  • {s}: {n} chunks")
    
    # Statistics
    abrogated_count = sum(1 for c in chunks if c.is_abrogated)
    markdown_count = sum(1 for c in chunks if c.markdown_source)
    avg_words = sum(c.word_count for c in chunks) / len(chunks) if chunks else 0
    
    print(f"\n📈 Statistics:")
    print(f"  • Abrogated/repealed articles: {abrogated_count}")
    print(f"  • From markdown source: {markdown_count}")
    print(f"  • Average words per chunk: {avg_words:.1f}")
    
    # Show sample chunks
    if chunks:
        print("\n🔍 Sample chunks (first 3):")
        for c in chunks[:3]:
            print("-" * 70)
            print(f"id={c.chunk_id}  words={c.word_count}  abrogated={c.is_abrogated}")
            if c.livre or c.titre or c.chapitre or c.section:
                hierarchy_parts = []
                if c.livre: hierarchy_parts.append(c.livre)
                if c.titre: hierarchy_parts.append(c.titre)
                if c.chapitre: hierarchy_parts.append(c.chapitre)
                if c.section: hierarchy_parts.append(c.section)
                if hierarchy_parts:
                    print(f"hierarchy: {' > '.join(hierarchy_parts)}")
            if c.cross_references:
                print(f"cross_refs: {', '.join(c.cross_references[:5])}")
            print("embedding_text preview:")
            preview = c.embedding_text[:200]
            if len(c.embedding_text) > 200:
                preview += "..."
            print(preview)
            print()

    if not chunks:
        print("\n⚠️  Warning: No chunks were created. The input may not contain any recognizable articles.")