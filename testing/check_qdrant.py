# check_qdrant.py
#!/usr/bin/env python
"""
Check Qdrant collections and verify data.
"""

from qdrant_client import QdrantClient

def check_qdrant():
    """Check what's in Qdrant."""
    
    client = QdrantClient(host="100.89.244.97", port=6333)
    
    # List all collections
    collections = client.get_collections()
    print("📁 Collections in Qdrant:")
    for c in collections.collections:
        print(f"   • {c.name}")
    
    print("\n" + "=" * 50)
    
    # Check specific collection
    collection_name = "code_penal"
    try:
        info = client.get_collection(collection_name)
        print(f"\n📊 Collection: {collection_name}")
        print(f"   Points count: {info.points_count}")
        print(f"   Vectors count: {info.vectors_count}")
        print(f"   Status: {info.status}")
        
        if info.points_count == 0:
            print("\n⚠️  Collection exists but has 0 points!")
            print("   This means no data was saved yet.")
            print("   The script saves in batches after every 10 chunks.")
            print("   Let it run until you see '✅ Stored X points' messages.")
        else:
            # Get some points to verify
            scroll_result = client.scroll(
                collection_name=collection_name,
                limit=3,
                with_payload=True,
                with_vectors=True,
            )
            
            points = scroll_result[0]
            if points:
                print(f"\n🔍 Sample points (first 3):")
                for i, point in enumerate(points[:3], 1):
                    print(f"\n   Point {i}:")
                    print(f"   ID: {point.id}")
                    print(f"   Vector dimension: {len(point.vector)}")
                    payload = point.payload
                    print(f"   Chunk ID: {payload.get('chunk_id', 'N/A')}")
                    print(f"   Article: {payload.get('article_label', 'N/A')}")
                    print(f"   Source: {payload.get('source', 'N/A')}")
                    
    except Exception as e:
        print(f"❌ Error checking collection {collection_name}: {e}")
        print("   Collection might not exist yet.")

if __name__ == "__main__":
    check_qdrant()