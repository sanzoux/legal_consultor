# run_embedder.py - Updated to save immediately
#!/usr/bin/env python
"""
Execute the RAG pipeline with the configured embedder.
This script reads existing chunks from JSONL files and embeds them into Qdrant.
SAVES EACH CHUNK IMMEDIATELY AFTER EMBEDDING.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from config import Config, create_embedder


class LegalDocumentEmbedder:
    """
    Main class for embedding legal documents.
    Saves each chunk immediately after embedding.
    """
    
    def __init__(
        self,
        embedder_type: str = "qwen",
        recreate_collections: bool = False,
    ):
        """
        Initialize the embedder.
        
        Args:
            embedder_type: "nomic" or "qwen"
            recreate_collections: Whether to recreate collections
        """
        self.embedder_type = embedder_type
        self.embedder = create_embedder(embedder_type)
        
        print(f"📏 Model: {self.embedder.model_name}")
        print(f"📏 Strategy: Full context - NO truncation")
        print(f"💾 Saving: Immediate (after each chunk)")
        
        # Initialize Qdrant client
        self.qdrant_client = QdrantClient(
            host=Config.QDRANT_HOST,
            port=Config.QDRANT_PORT,
        )
        
        self.recreate_collections = recreate_collections
        
        # Ensure chunks directory exists
        Config.CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
        
        # Track statistics
        self.total_chunks = 0
        self.successful_chunks = 0
        self.failed_chunks = 0
    
    def _create_collection(self, collection_name: str):
        """
        Create Qdrant collection if it doesn't exist.
        """
        collections = self.qdrant_client.get_collections()
        collection_names = [c.name for c in collections.collections]
        
        if self.recreate_collections and collection_name in collection_names:
            self.qdrant_client.delete_collection(collection_name)
            print(f"🗑️  Deleted existing collection: {collection_name}")
        
        if collection_name not in collection_names:
            self.qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.embedder.get_embedding_dimension(),
                    distance=Distance.COSINE,
                ),
            )
            print(f"✅ Created collection: {collection_name}")
            print(f"   Using model: {self.embedder.model_name}")
            print(f"   Vector dimension: {self.embedder.get_embedding_dimension()}")
        else:
            print(f"📁 Using existing collection: {collection_name}")
    
    def load_chunks_from_jsonl(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load chunks from a JSONL file."""
        chunks = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
        return chunks
    
    def embed_chunk_with_retry(self, text: str, chunk_id: str, max_retries: int = 3) -> Optional[List[float]]:
        """Embed a single chunk with retry logic."""
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    wait_time = 3 * (attempt + 1)
                    print(f"   ⏳ Retry {attempt+1}/{max_retries} in {wait_time}s...")
                    time.sleep(wait_time)
                
                embedding = self.embedder.embed_text(text)
                if embedding is not None:
                    return embedding
                else:
                    print(f"   ⚠️  Embedding returned None (attempt {attempt+1}/{max_retries})")
                    
            except Exception as e:
                print(f"   ❌ Error on attempt {attempt+1}/{max_retries}: {e}")
                if attempt == max_retries - 1:
                    return None
        
        return None
    
    def process_chunks_file(
        self,
        chunks_file: Path,
        collection_name: Optional[str] = None,
    ) -> int:
        """
        Process a single JSONL chunks file: embed and store in Qdrant.
        SAVES EACH CHUNK IMMEDIATELY.
        """
        print(f"\n📄 Processing chunks: {chunks_file.name}")
        
        # Load chunks from JSONL
        chunk_dicts = self.load_chunks_from_jsonl(chunks_file)
        print(f"   → Loaded {len(chunk_dicts)} chunks")
        
        if not chunk_dicts:
            print("   ⚠️  No chunks found in file")
            return 0
        
        # Determine collection name
        if collection_name is None:
            collection_name = chunks_file.stem.replace("_chunks", "")
        
        # Create collection FIRST
        self._create_collection(collection_name)
        
        print(f"   → Processing {len(chunk_dicts)} chunks with {self.embedder.model_name}...")
        print("   💾 Saving each chunk IMMEDIATELY to Qdrant")
        print("-" * 50)
        
        successful_count = 0
        failed_count = 0
        failed_chunks = []
        
        start_time = time.time()
        
        for idx, chunk_dict in enumerate(chunk_dicts, 1):
            chunk_id = chunk_dict.get("chunk_id", f"chunk_{idx}")
            
            # Get embedding text
            if "embedding_text" in chunk_dict and chunk_dict["embedding_text"]:
                text = chunk_dict["embedding_text"]
            else:
                doc_title = chunk_dict.get("doc_title", "")
                article_label = chunk_dict.get("article_label", "")
                raw_text = chunk_dict.get("raw_text", "")
                text = f"{doc_title}\n{article_label}\n\n{raw_text}"
            
            text_len = len(text)
            print(f"\n   [{idx}/{len(chunk_dicts)}] {chunk_id} ({text_len} chars)")
            
            # Skip empty texts
            if not text or not text.strip():
                print(f"   ⚠️  Empty text, skipping")
                failed_chunks.append((chunk_id, "Empty text"))
                failed_count += 1
                continue
            
            # Embed with retry
            embedding = self.embed_chunk_with_retry(text, chunk_id)
            
            if embedding is not None:
                # Prepare payload
                payload = {
                    "chunk_id": chunk_dict.get("chunk_id", f"chunk_{idx}"),
                    "source": chunk_dict.get("source", "unknown"),
                    "doc_title": chunk_dict.get("doc_title", "Unknown"),
                    "article_number": chunk_dict.get("article_number"),
                    "article_label": chunk_dict.get("article_label"),
                    "livre": chunk_dict.get("livre"),
                    "titre": chunk_dict.get("titre"),
                    "chapitre": chunk_dict.get("chapitre"),
                    "section": chunk_dict.get("section"),
                    "raw_text": chunk_dict.get("raw_text", ""),
                    "embedding_text": chunk_dict.get("embedding_text", ""),
                    "notes": chunk_dict.get("notes", []),
                    "cross_references": chunk_dict.get("cross_references", []),
                    "is_abrogated": chunk_dict.get("is_abrogated", False),
                    "word_count": chunk_dict.get("word_count", 0),
                    "file_name": chunks_file.name,
                    "embedding_model": self.embedder.model_name,
                    "embedding_server": f"{Config.OLLAMA_HOST}:{Config.OLLAMA_PORT}",
                }
                
                # Save IMMEDIATELY to Qdrant
                try:
                    point = PointStruct(
                        id=int(time.time() * 1000) + idx,
                        vector=embedding,
                        payload=payload,
                    )
                    
                    self.qdrant_client.upsert(
                        collection_name=collection_name,
                        points=[point],
                    )
                    print(f"   ✅ Embedded and saved to Qdrant")
                    successful_count += 1
                    
                except Exception as e:
                    print(f"   ❌ Failed to save to Qdrant: {e}")
                    failed_chunks.append((chunk_id, f"Qdrant save error: {e}"))
                    failed_count += 1
            else:
                print(f"   ❌ Failed to embed")
                failed_chunks.append((chunk_id, "Embedding failed"))
                failed_count += 1
            
            # Show progress every 10 chunks
            if idx % 10 == 0:
                print(f"\n   📊 Progress: {idx}/{len(chunk_dicts)} chunks processed")
                print(f"   📊 Saved: {successful_count} chunks to Qdrant")
                print(f"   ⏱️  Elapsed: {time.time() - start_time:.1f}s")
        
        elapsed_time = time.time() - start_time
        print(f"\n   ⏱️  Processing completed in {elapsed_time:.1f}s")
        print(f"   📊 Final Stats: {successful_count} successful, {failed_count} failed")
        
        # Show failed chunks if any
        if failed_chunks:
            print(f"\n   ⚠️  Failed chunks ({len(failed_chunks)}):")
            for chunk_id, reason in failed_chunks[:10]:
                print(f"      - {chunk_id}: {reason}")
            if len(failed_chunks) > 10:
                print(f"      ... and {len(failed_chunks) - 10} more")
        
        # Update global statistics
        self.total_chunks += len(chunk_dicts)
        self.successful_chunks += successful_count
        self.failed_chunks += failed_count
        
        print(f"\n   ✅ Collection '{collection_name}' has {successful_count} points")
        return successful_count
    
    def process_all_chunks(
        self,
        chunks_dir: Optional[str] = None,
        collection_prefix: Optional[str] = None,
    ):
        """Process all JSONL chunks files in a directory."""
        chunks_dir = chunks_dir or Config.CHUNKS_DIR
        chunks_path = Path(chunks_dir)
        
        if not chunks_path.exists():
            print(f"❌ Directory not found: {chunks_dir}")
            return
        
        jsonl_files = list(chunks_path.glob("*_chunks.jsonl"))
        if not jsonl_files:
            jsonl_files = list(chunks_path.glob("*.jsonl"))
        
        if not jsonl_files:
            print(f"⚠️  No JSONL chunks files found in {chunks_dir}")
            return
        
        print(f"\n📁 Found {len(jsonl_files)} chunks files")
        print(f"🧠 Using embedding model: {self.embedder.model_name}")
        print(f"🌐 Ollama Server: {Config.OLLAMA_HOST}:{Config.OLLAMA_PORT}")
        print(f"💾 Saving: Immediate (after each chunk)")
        print("-" * 70)
        
        total_points = 0
        processed_collections = []
        
        for jsonl_file in jsonl_files:
            base_name = jsonl_file.stem.replace("_chunks", "")
            if collection_prefix:
                collection_name = f"{collection_prefix}_{base_name}"
            else:
                collection_name = base_name
            
            points = self.process_chunks_file(
                jsonl_file,
                collection_name=collection_name,
            )
            total_points += points
            processed_collections.append(collection_name)
        
        print("\n" + "=" * 70)
        print("📊 Final Summary")
        print("=" * 70)
        print(f"✅ Total points stored: {total_points}")
        print(f"📊 Total chunks: {self.total_chunks}")
        print(f"   ✅ Successful: {self.successful_chunks}")
        print(f"   ❌ Failed: {self.failed_chunks}")
        print(f"📁 Collections created/updated:")
        for coll in processed_collections:
            print(f"   • {coll}")
        print("=" * 70)
        
        return processed_collections
    
    def search(
        self,
        collection_name: str,
        query: str,
        limit: int = 5,
        filter_abrogated: bool = True,
        filter_source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar chunks in a specific collection."""
        query_embedding = self.embedder.embed_text(query)
        
        if query_embedding is None:
            print("❌ Failed to embed query")
            return []
        
        must_conditions = []
        if filter_abrogated:
            must_conditions.append(
                FieldCondition(
                    key="is_abrogated",
                    match=MatchValue(value=False),
                )
            )
        if filter_source:
            must_conditions.append(
                FieldCondition(
                    key="source",
                    match=MatchValue(value=filter_source),
                )
            )
        
        filter_obj = Filter(must=must_conditions) if must_conditions else None
        
        try:
            results = self.qdrant_client.search(
                collection_name=collection_name,
                query_vector=query_embedding,
                limit=limit,
                query_filter=filter_obj,
            )
        except Exception as e:
            print(f"❌ Error searching collection {collection_name}: {e}")
            return []
        
        formatted_results = []
        for result in results:
            formatted_results.append({
                "score": result.score,
                "chunk_id": result.payload.get("chunk_id"),
                "article_label": result.payload.get("article_label"),
                "livre": result.payload.get("livre"),
                "titre": result.payload.get("titre"),
                "chapitre": result.payload.get("chapitre"),
                "section": result.payload.get("section"),
                "raw_text": result.payload.get("raw_text"),
                "is_abrogated": result.payload.get("is_abrogated"),
                "cross_references": result.payload.get("cross_references"),
                "source": result.payload.get("source"),
                "embedding_model": result.payload.get("embedding_model"),
            })
        
        return formatted_results
    
    def delete_collection(self, collection_name: str):
        """Delete a specific Qdrant collection."""
        try:
            self.qdrant_client.delete_collection(collection_name)
            print(f"🗑️  Deleted collection: {collection_name}")
        except Exception as e:
            print(f"❌ Error deleting collection: {e}")
    
    def list_collections(self) -> List[str]:
        """List all Qdrant collections."""
        try:
            collections = self.qdrant_client.get_collections()
            return [c.name for c in collections.collections]
        except Exception as e:
            print(f"❌ Error listing collections: {e}")
            return []


def setup_argparse():
    """Setup command line arguments."""
    parser = argparse.ArgumentParser(
        description="Embed legal document chunks from JSONL files into Qdrant"
    )
    
    parser.add_argument(
        "--embedder",
        type=str,
        default="qwen",
        choices=["nomic", "qwen"],
        help="Embedder to use (default: qwen)"
    )
    
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Recreate collections before processing"
    )
    
    parser.add_argument(
        "--file",
        type=str,
        help="Process a specific chunks JSONL file instead of all files"
    )
    
    parser.add_argument(
        "--prefix",
        type=str,
        help="Prefix for collection names (default: None)"
    )
    
    parser.add_argument(
        "--list-collections",
        action="store_true",
        help="List all collections in Qdrant"
    )
    
    parser.add_argument(
        "--search",
        type=str,
        help="Search query"
    )
    
    parser.add_argument(
        "--collection",
        type=str,
        help="Collection name for search (required with --search)"
    )
    
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of search results (default: 5)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose output including config"
    )
    
    return parser


def list_collections():
    """List all collections in Qdrant."""
    embedder = LegalDocumentEmbedder()
    collections = embedder.list_collections()
    
    print("\n" + "=" * 70)
    print("📁 Qdrant Collections")
    print("=" * 70)
    
    if not collections:
        print("❌ No collections found")
    else:
        print(f"Found {len(collections)} collections:\n")
        for i, coll in enumerate(collections, 1):
            print(f"{i:2d}. {coll}")
    
    print("=" * 70)


def search_collection(collection_name: str, query: str, limit: int = 5, embedder_type: str = "qwen"):
    """Search a specific collection."""
    print("\n" + "=" * 70)
    print(f"🔍 Searching Collection: {collection_name}")
    print("=" * 70)
    print(f"Query: '{query}'")
    print("-" * 70)
    
    embedder = LegalDocumentEmbedder(embedder_type=embedder_type)
    results = embedder.search(collection_name, query, limit=limit)
    
    if not results:
        print("❌ No results found")
        return
    
    print(f"\n📊 Found {len(results)} results:\n")
    for i, result in enumerate(results, 1):
        print(f"{i}. Score: {result['score']:.4f}")
        print(f"   Article: {result.get('article_label', 'N/A')}")
        
        hierarchy = []
        if result.get('livre'): hierarchy.append(result['livre'])
        if result.get('titre'): hierarchy.append(result['titre'])
        if result.get('chapitre'): hierarchy.append(result['chapitre'])
        if result.get('section'): hierarchy.append(result['section'])
        if hierarchy:
            print(f"   Hierarchy: {' > '.join(hierarchy)}")
        
        print(f"   Text: {result.get('raw_text', '')[:200]}...")
        
        if result.get('cross_references'):
            print(f"   Cross-refs: {', '.join(result['cross_references'][:3])}")
        print()


def test_embedder(embedder_type: str):
    """Test a single embedding to verify everything works."""
    print("\n" + "=" * 70)
    print(f"🧪 Testing {embedder_type.upper()} Embedder")
    print("=" * 70)
    
    embedder = create_embedder(embedder_type)
    
    info = embedder.get_model_info()
    print(f"\n📋 Model Information:")
    print(f"   Model: {info.get('model')}")
    print(f"   Dimension: {info.get('dimension')}")
    print(f"   Server: {info.get('server')}")
    print(f"   Connection: {'✅ OK' if info.get('connection_ok') else '❌ Failed'}")
    
    if not info.get('connection_ok'):
        print("\n❌ Cannot connect to Ollama server. Please check:")
        print(f"   1. Ollama is running on {Config.OLLAMA_HOST}")
        print(f"   2. Port {Config.OLLAMA_PORT} is accessible")
        print(f"   3. The model '{info.get('model')}' is available")
        return False
    
    test_texts = [
        "La loi pénale détermine les infractions.",
        "Le terrorisme est un crime grave.",
        "Les droits de l'homme sont protégés par la loi."
    ]
    
    print("\n🔬 Testing embeddings...")
    for text in test_texts:
        embedding = embedder.embed_text(text)
        if embedding:
            print(f"   ✅ '{text[:30]}...' → {len(embedding)} dimensions")
        else:
            print(f"   ❌ Failed to embed '{text[:30]}...'")
    
    return True


def process_documents(
    embedder_type: str = "qwen",
    recreate: bool = False,
    specific_file: Optional[str] = None,
    prefix: Optional[str] = None,
    verbose: bool = False,
):
    """
    Main processing function.
    """
    
    print("\n" + "=" * 70)
    print("🚀 Legal Document Embedder")
    print("=" * 70)
    print("📏 NO TRUNCATION - Using full context")
    print("💾 SAVING IMMEDIATELY - Each chunk saved after embedding")
    print("-" * 70)
    
    if verbose:
        Config.print_config()
    else:
        print(f"\n🔹 Configuration:")
        print(f"   Embedder: {embedder_type}")
        print(f"   Ollama Server: {Config.get_ollama_base_url()}")
        print(f"   Qdrant Server: {Config.get_qdrant_base_url()}")
        print(f"   Chunks Directory: {Config.CHUNKS_DIR}")
        print(f"   Strategy: Full context - NO truncation")
    
    if not test_embedder(embedder_type):
        print("\n❌ Embedder test failed. Exiting.")
        return
    
    print("\n🔧 Initializing embedder...")
    embedder = LegalDocumentEmbedder(
        embedder_type=embedder_type,
        recreate_collections=recreate,
    )
    
    if specific_file:
        file_path = Path(specific_file)
        if not file_path.exists():
            print(f"\n❌ File not found: {specific_file}")
            return
        
        base_name = file_path.stem.replace("_chunks", "")
        if prefix:
            collection_name = f"{prefix}_{base_name}"
        else:
            collection_name = base_name
        
        points = embedder.process_chunks_file(
            file_path,
            collection_name=collection_name,
        )
        print(f"\n✅ Processed {points} chunks into collection: {collection_name}")
        
    else:
        processed = embedder.process_all_chunks(
            chunks_dir=Config.CHUNKS_DIR,
            collection_prefix=prefix,
        )
        
        if processed:
            print(f"\n✅ Processed {len(processed)} collections")
            print(f"   Collections: {', '.join(processed)}")


def main():
    """Main entry point."""
    
    parser = setup_argparse()
    args = parser.parse_args()
    
    if args.list_collections:
        list_collections()
        return
    
    if args.search:
        if not args.collection:
            print("❌ --collection is required when using --search")
            sys.exit(1)
        search_collection(
            args.collection,
            args.search,
            args.limit,
            args.embedder
        )
        return
    
    try:
        process_documents(
            embedder_type=args.embedder,
            recreate=args.recreate,
            specific_file=args.file,
            prefix=args.prefix,
            verbose=args.verbose,
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()