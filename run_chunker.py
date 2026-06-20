# rag_pipleline.py
#!/usr/bin/env python
"""
RAG Pipeline for Legal Documents - Minimal Version
"""

import json
from pathlib import Path
from legal_chunker import chunk_document


def process_legal_document(file_path: str, doc_title: str, output_dir: str = "data/chunks"):
    """
    Process a legal document and save chunks as JSONL.
    
    Args:
        file_path: Path to the markdown/plaintext file
        doc_title: Document title
        output_dir: Directory to save output
    
    Returns:
        Number of chunks created
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Read file
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Chunk the document
    chunks = chunk_document(text, doc_title)
    
    # Generate output filename from input file
    input_name = Path(file_path).stem
    output_file = output_path / f"{input_name}_chunks.jsonl"
    
    # Save chunks as JSONL
    with open(output_file, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    
    print(f"✅ {input_name}: {len(chunks)} chunks → {output_file}")
    return len(chunks)


def main():
    """Process all legal documents."""
    
    # List of documents to process
    documents = [
        ("data/markdown/code_penal.md", "Code Pénal Marocain"),
        ("data/markdown/justice_militaire.md", "Code de Justice Militaire Marocain"),
    ]
    
    total_chunks = 0
    
    for file_path, doc_title in documents:
        if Path(file_path).exists():
            chunks_count = process_legal_document(file_path, doc_title)
            total_chunks += chunks_count
        else:
            print(f"⚠️  File not found: {file_path}")
    
    print(f"\n✅ Done! Total chunks: {total_chunks}")
    print(f"📁 Output directory: ./data/chunks/")


if __name__ == "__main__":
    main()