# test_embedder.py
#!/usr/bin/env python
"""
Test embedding individual chunks to find the problematic one.
"""

import json
import time
import sys
from embedders import QwenEmbedder

def test_chunks():
    """Test embedding each chunk to find the problematic one."""
    
    print("🔧 Initializing embedder...")
    print("📋 Using model: qwen3-embedding:8b (from remote server)")
    print("-" * 50)
    
    # Use qwen3-embedding:8b - the model that actually exists on your server
    embedder = QwenEmbedder(
        model="qwen3-embedding:8b",  # Use :8b, not :latest
        show_progress=True,
        batch_size=1,
        max_retries=3,
        timeout=120,
    )
    
    # Check connection
    if not embedder.check_connection():
        print("❌ Cannot connect to Ollama server at", embedder.base_url)
        return
    
    # Load chunks
    try:
        with open("data/chunks/code_penal_chunks.jsonl", "r", encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        print("❌ File not found: data/chunks/code_penal_chunks.jsonl")
        return
    
    print(f"\n📊 Found {len(chunks)} chunks to test")
    print("=" * 70)
    
    success_count = 0
    fail_count = 0
    large_chunks = []
    total_time = 0
    
    # Test first 10 chunks
    test_limit = min(10, len(chunks))
    
    for i in range(test_limit):
        chunk = chunks[i]
        chunk_id = chunk.get("chunk_id", f"chunk_{i}")
        text = chunk.get("embedding_text", "")
        
        if not text:
            print(f"⚠️  {chunk_id}: Empty text, skipping")
            continue
        
        text_len = len(text)
        print(f"\n🔍 Testing {chunk_id} ({text_len} chars)...")
        
        if text_len > 5000:
            large_chunks.append((chunk_id, text_len))
            print(f"   📏 Large chunk detected!")
        
        try:
            start_time = time.time()
            embedding = embedder.embed_text(text)
            elapsed = time.time() - start_time
            total_time += elapsed
            
            if embedding:
                print(f"   ✅ Success: {len(embedding)} dimensions (took {elapsed:.1f}s)")
                success_count += 1
            else:
                print(f"   ❌ Failed to get embedding (took {elapsed:.1f}s)")
                fail_count += 1
        except Exception as e:
            print(f"   ❌ Error: {e}")
            fail_count += 1
        
        time.sleep(0.5)
    
    print("\n" + "=" * 70)
    print(f"📊 Results:")
    print(f"   ✅ Success: {success_count}")
    print(f"   ❌ Failed: {fail_count}")
    print(f"   ⏱️  Total time: {total_time:.1f}s")
    print(f"   ⏱️  Average time: {total_time/test_limit:.1f}s per chunk" if test_limit > 0 else "")

if __name__ == "__main__":
    test_chunks()