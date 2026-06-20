"""
Example: Process legal documents with the legal chunker
"""
import sys
from pathlib import Path

# Add the parent directory (project root) to Python path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Import from chunkers
from chunkers.legal_chunker import LegalDocumentChunker, LegalChunk, chunk_legal_document
from embedders import NomicEmbedder, QwenEmbedder
import numpy as np
import time


def process_legal_document():
    """Process the Moroccan Penal Code with legal chunking"""
    print("=" * 60)
    print("PROCESSING LEGAL DOCUMENT")
    print("=" * 60)
    
    # File path
    project_root = Path(__file__).resolve().parent.parent
    file_path = project_root / "data" / "markdown" / "code_penal.md"
    
    if not file_path.exists():
        print(f"Error: File not found at {file_path}")
        print(f"Current directory: {Path.cwd()}")
        print("Please ensure the file exists in data/markdown/")
        return None
    
    # Chunk the document
    print(f"\nChunking: {file_path.name}")
    print("-" * 40)
    
    start_time = time.time()
    
    chunker = LegalDocumentChunker(
        chunk_by_article=True,
        max_chunk_size=2000,
        min_chunk_size=200,
        include_footnotes=True
    )
    
    chunks = chunker.chunk_file(str(file_path))
    
    chunk_time = time.time() - start_time
    
    print(f"Generated {len(chunks)} chunks in {chunk_time:.2f} seconds")
    
    # Show statistics
    stats = chunker.get_chunk_statistics(chunks)
    print(f"\nStatistics:")
    print(f"  Average chunk size: {stats['avg_chunk_size']:.0f} characters")
    print(f"  Min chunk size: {stats['min_chunk_size']} characters")
    print(f"  Max chunk size: {stats['max_chunk_size']} characters")
    print(f"  Total articles found: {stats['total_articles']}")
    print(f"  Chunk types: {stats['chunk_types']}")
    print(f"  Hierarchy levels: {stats['hierarchy_breakdown']}")
    
    # Show sample chunks
    print(f"\nSample Chunks (first 5):")
    print("-" * 40)
    
    for i, chunk in enumerate(chunks[:5]):
        print(f"\nChunk {i+1}:")
        print(f"  Type: {chunk.content_type}")
        print(f"  Articles: {chunk.article_numbers[:3]}{'...' if len(chunk.article_numbers) > 3 else ''}")
        print(f"  Hierarchy: {chunk.legal_hierarchy}")
        print(f"  Size: {chunk.metadata['char_count']} characters")
        preview = chunk.text[:150].replace('\n', ' ')
        print(f"  Preview: {preview}...")
        if chunk.has_footnotes:
            print(f"  Has footnotes: Yes")
    
    return chunks


def process_with_embeddings(chunks):
    """Process chunks with embedding models"""
    print("\n" + "=" * 60)
    print("EMBEDDING LEGAL CHUNKS")
    print("=" * 60)
    
    if not chunks:
        print("No chunks to embed.")
        return
    
    # Filter out empty or very small chunks
    valid_chunks = [chunk for chunk in chunks if len(chunk.text.strip()) > 50]
    print(f"\nFiltered {len(chunks)} chunks to {len(valid_chunks)} valid chunks")
    
    # Extract text from chunks (limit for demo)
    texts = [chunk.text for chunk in valid_chunks[:50]]  # First 50 chunks for demo
    print(f"Embedding {len(texts)} chunks...")
    
    # Process with Nomic (faster)
    print("\n" + "-" * 40)
    print("Processing with Nomic (nomic-embed-text-v2-moe)...")
    print("-" * 40)
    
    try:
        nomic_embedder = NomicEmbedder()
        start_time = time.time()
        nomic_embeddings = nomic_embedder.embed(texts, return_numpy=True)
        nomic_time = time.time() - start_time
        
        print(f"  ✅ Generated {len(nomic_embeddings)} embeddings")
        print(f"  ⏱️  Time: {nomic_time:.2f} seconds")
        print(f"  📊 Dimension: {len(nomic_embeddings[0]) if nomic_embeddings else 0}")
        
        if nomic_embeddings:
            # Check normalization
            norm = np.linalg.norm(nomic_embeddings[0])
            print(f"  📐 Vector norm: {norm:.4f} (should be ~1.0)")
            print(f"  🔢 First 5 values: {nomic_embeddings[0][:5]}")
            
    except Exception as e:
        print(f"  ❌ Error with Nomic: {e}")
    
    # Process with Qwen (more powerful, slower)
    print("\n" + "-" * 40)
    print("Processing with Qwen (qwen3-embedding:8b)...")
    print("-" * 40)
    
    try:
        # Use QwenEmbedder but with the specific model name
        qwen_embedder = QwenEmbedder()
        # Override model name to match what you pulled
        qwen_embedder.model_name = "qwen3-embedding:8b"
        
        start_time = time.time()
        qwen_embeddings = qwen_embedder.embed(texts[:10], return_numpy=True)  # Limit for speed
        qwen_time = time.time() - start_time
        
        print(f"  ✅ Generated {len(qwen_embeddings)} embeddings")
        print(f"  ⏱️  Time: {qwen_time:.2f} seconds")
        print(f"  📊 Dimension: {len(qwen_embeddings[0]) if qwen_embeddings else 0}")
        
        if qwen_embeddings:
            # Check normalization
            norm = np.linalg.norm(qwen_embeddings[0])
            print(f"  📐 Vector norm: {norm:.4f} (should be ~1.0)")
            print(f"  🔢 First 5 values: {qwen_embeddings[0][:5]}")
            
    except Exception as e:
        print(f"  ❌ Error with Qwen: {e}")


def search_legal_chunks(chunks):
    """Search for specific legal concepts in chunks"""
    print("\n" + "=" * 60)
    print("SEARCHING LEGAL CONCEPTS")
    print("=" * 60)
    
    # Keywords to search (French legal terms)
    search_terms = [
        ("corruption", "Corruption"),
        ("vol", "Theft"),
        ("terrorisme", "Terrorism"),
        ("assassinat", "Assassination"),
        ("peine de mort", "Death penalty"),
        ("homicide", "Homicide"),
        ("viol", "Rape"),
        ("escroquerie", "Fraud"),
        ("recel", "Receiving stolen goods"),
        ("contrefaçon", "Counterfeiting")
    ]
    
    for term_fr, term_en in search_terms:
        print(f"\n🔍 '{term_fr}' ({term_en}):")
        print("-" * 40)
        
        results = []
        for chunk in chunks:
            if term_fr.lower() in chunk.text.lower():
                results.append(chunk)
        
        print(f"Found in {len(results)} chunks")
        
        for i, chunk in enumerate(results[:3]):
            print(f"\n  Result {i+1}:")
            print(f"    Articles: {chunk.article_numbers[:3]}{'...' if len(chunk.article_numbers) > 3 else ''}")
            hierarchy_str = ' > '.join([f'{k}:{v}' for k, v in chunk.legal_hierarchy.items() if v])
            print(f"    Hierarchy: {hierarchy_str if hierarchy_str else 'Root'}")
            preview = chunk.text[:150].replace('\n', ' ')
            print(f"    Preview: {preview}...")


def save_chunks_to_file(chunks):
    """Save chunks to a file for later use"""
    print("\n" + "=" * 60)
    print("SAVING CHUNKS")
    print("=" * 60)
    
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "data" / "output" / "legal_chunks"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as text file
    output_file = output_dir / "chunks_summary.txt"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("LEGAL DOCUMENT CHUNKS SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total chunks: {len(chunks)}\n\n")
        
        for i, chunk in enumerate(chunks):
            f.write(f"CHUNK {i+1}\n")
            f.write(f"Type: {chunk.content_type}\n")
            f.write(f"Articles: {', '.join(chunk.article_numbers[:5])}{'...' if len(chunk.article_numbers) > 5 else ''}\n")
            hierarchy_str = ' > '.join([f'{k}:{v}' for k, v in chunk.legal_hierarchy.items() if v])
            f.write(f"Hierarchy: {hierarchy_str if hierarchy_str else 'Root'}\n")
            f.write(f"Size: {chunk.metadata['char_count']} characters\n")
            f.write("-" * 30 + "\n")
            f.write(chunk.text[:500])
            f.write("\n\n" + "=" * 50 + "\n\n")
    
    print(f"✅ Chunks summary saved to: {output_file}")
    
    # Save full chunks as JSON
    import json
    json_file = output_dir / "chunks_full.json"
    
    chunks_data = []
    for chunk in chunks:
        chunks_data.append({
            'chunk_id': chunk.chunk_id,
            'text': chunk.text,
            'source_file': chunk.source_file,
            'legal_hierarchy': chunk.legal_hierarchy,
            'article_numbers': chunk.article_numbers,
            'content_type': chunk.content_type,
            'has_footnotes': chunk.has_footnotes,
            'metadata': chunk.metadata
        })
    
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Full chunks saved to: {json_file}")
    
    # Also save just the text for embedding
    text_file = output_dir / "chunks_text.txt"
    with open(text_file, 'w', encoding='utf-8') as f:
        for i, chunk in enumerate(chunks):
            f.write(f"--- CHUNK {i+1} ---\n")
            f.write(f"Articles: {', '.join(chunk.article_numbers[:5])}{'...' if len(chunk.article_numbers) > 5 else ''}\n")
            f.write(f"Hierarchy: {chunk.legal_hierarchy}\n")
            f.write("-" * 30 + "\n")
            f.write(chunk.text)
            f.write("\n\n")
    
    print(f"✅ Chunk texts saved to: {text_file}")


def main():
    """Main function"""
    print("=" * 60)
    print("LEGAL DOCUMENT PROCESSING PIPELINE")
    print("=" * 60)
    print(f"Project root: {Path(__file__).resolve().parent.parent}")
    print(f"Current working directory: {Path.cwd()}")
    
    try:
        # Process the legal document
        chunks = process_legal_document()
        
        if chunks:
            # Embed the chunks
            process_with_embeddings(chunks)
            
            # Search for legal concepts
            search_legal_chunks(chunks)
            
            # Save chunks to file
            save_chunks_to_file(chunks)
            
            print(f"\n📊 Summary:")
            print(f"  Total chunks: {len(chunks)}")
            print(f"  Total articles: {sum(len(c.article_numbers) for c in chunks)}")
        
        print("\n" + "=" * 60)
        print("✅ Processing complete!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()