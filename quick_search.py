# quick_search.py
#!/usr/bin/env python
"""
Quick similarity search on legal documents.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from config import Config, create_embedder

def quick_search(query: str, limit: int = 5):
    """Quick search function."""
    
    # Initialize
    embedder = create_embedder("qwen")
    client = QdrantClient(host=Config.QDRANT_HOST, port=Config.QDRANT_PORT)
    collection = "code_penal"
    
    print(f"\n🔍 Searching: '{query}'")
    print("-" * 70)
    
    # Embed query
    query_vector = embedder.embed_text(query)
    if query_vector is None:
        print("❌ Failed to embed query")
        return
    
    # Search in Qdrant using query_points
    results = client.query_points(
        collection_name=collection,
        query=query_vector,
        limit=limit,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="is_abrogated",
                    match=MatchValue(value=False)
                )
            ]
        )
    )
    
    # Display results
    if not results.points:
        print("❌ No results found")
        return
    
    print(f"\n📊 Found {len(results.points)} results:\n")
    
    for i, point in enumerate(results.points, 1):
        payload = point.payload
        print(f"{'=' * 70}")
        print(f"{i}. Score: {point.score:.4f}")
        print(f"   Article: {payload.get('article_label', 'N/A')}")
        
        # Show hierarchy
        hierarchy = []
        for key in ['livre', 'titre', 'chapitre', 'section']:
            if payload.get(key):
                hierarchy.append(payload[key])
        if hierarchy:
            print(f"   Hierarchy: {' > '.join(hierarchy)}")
        
        text = payload.get('raw_text', '')
        if len(text) > 300:
            print(f"   Text: {text[:300]}...")
        else:
            print(f"   Text: {text}")
        print(f"   Source: {payload.get('source', 'N/A')}")
        print(f"   Status: {'❌ Abrogated' if payload.get('is_abrogated') else '✅ Active'}")

if __name__ == "__main__":
    # Example searches
    quick_search("violence contre les femmes")
