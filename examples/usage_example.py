"""
Examples of using the embedder modules
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embedders import (
    embed_with_nomic,
    embed_with_qwen,
    NomicEmbedder,
    QwenEmbedder,
    nomic_embedder,
    qwen_embedder
)
from utils import cosine_similarity, compare_models, find_most_similar
import numpy as np

# ============================================
# EXAMPLE 1: Using convenience functions
# ============================================
print("=" * 60)
print("EXAMPLE 1: Using convenience functions")
print("=" * 60)

text = "The quick brown fox jumps over the lazy dog"

# Using Nomic
nomic_emb = embed_with_nomic(text)
print(f"Nomic embedding: {len(nomic_emb[0])} dimensions")
print(f"First 5 values: {nomic_emb[0][:5]}")

# Using Qwen
qwen_emb = embed_with_qwen(text)
print(f"Qwen embedding: {len(qwen_emb[0])} dimensions")
print(f"First 5 values: {qwen_emb[0][:5]}")

# ============================================
# EXAMPLE 2: Using the embedder classes
# ============================================
print("\n" + "=" * 60)
print("EXAMPLE 2: Using the embedder classes")
print("=" * 60)

# Create embedder instances
nomic = NomicEmbedder()
qwen = QwenEmbedder()

# Get model info
print("Nomic model info:")
for key, value in nomic.get_model_info().items():
    print(f"  {key}: {value}")

print("\nQwen model info:")
for key, value in qwen.get_model_info().items():
    print(f"  {key}: {value}")

# ============================================
# EXAMPLE 3: Batch processing
# ============================================
print("\n" + "=" * 60)
print("EXAMPLE 3: Batch processing")
print("=" * 60)

texts = [
    "Artificial intelligence is transforming healthcare",
    "Machine learning models learn from data patterns",
    "Natural language processing enables human-computer interaction",
    "Computer vision is used in autonomous vehicles",
    "Deep learning requires significant computational resources"
]

# Process with Nomic
nomic_results = nomic.embed_batch(
    texts,
    show_progress=True,
    return_metadata=True
)

print(f"\nNomic batch results:")
print(f"  Dimension: {nomic_results['dimension']}")
print(f"  Successful: {nomic_results['successful']}/{nomic_results['num_texts']}")
print(f"  Time: {nomic_results['total_time']:.2f}s")

# Process with Qwen
qwen_results = qwen.embed_batch(
    texts,
    show_progress=True,
    return_metadata=True
)

print(f"\nQwen batch results:")
print(f"  Dimension: {qwen_results['dimension']}")
print(f"  Successful: {qwen_results['successful']}/{qwen_results['num_texts']}")
print(f"  Time: {qwen_results['total_time']:.2f}s")

# ============================================
# EXAMPLE 4: Using singleton instances
# ============================================
print("\n" + "=" * 60)
print("EXAMPLE 4: Using singleton instances")
print("=" * 60)

# Use the pre-instantiated embedders
text = "Hello world"
nomic_emb = nomic_embedder.embed(text)
qwen_emb = qwen_embedder.embed(text)

print(f"Nomic (singleton): {len(nomic_emb[0])} dims")
print(f"Qwen (singleton): {len(qwen_emb[0])} dims")

# ============================================
# EXAMPLE 5: Instruction-based embeddings
# ============================================
print("\n" + "=" * 60)
print("EXAMPLE 5: Instruction-based embeddings")
print("=" * 60)

# Nomic with instructions
query_text = "What is machine learning?"
doc_text = "Machine learning is a subset of artificial intelligence"

nomic_query = nomic.embed_with_instructions(query_text, is_query=True)
nomic_doc = nomic.embed_with_instructions(doc_text, is_query=False)

similarity = cosine_similarity(nomic_query[0], nomic_doc[0])
print(f"Nomic with instructions - Query-Doc similarity: {similarity:.4f}")

# Qwen with instructions
qwen_query = qwen.embed_with_instructions(query_text, task_type='retrieval')
qwen_doc = qwen.embed_with_instructions(doc_text, task_type='retrieval')

similarity = cosine_similarity(qwen_query[0], qwen_doc[0])
print(f"Qwen with instructions - Query-Doc similarity: {similarity:.4f}")

# ============================================
# EXAMPLE 6: Semantic search
# ============================================
print("\n" + "=" * 60)
print("EXAMPLE 6: Semantic search")
print("=" * 60)

documents = [
    "Climate change is driven by greenhouse gas emissions",
    "Renewable energy sources include solar and wind power",
    "Carbon dioxide is a major greenhouse gas",
    "Solar panels convert sunlight into electricity",
    "Wind turbines generate power from wind energy"
]

query = "What are the main causes of climate change?"

# Generate embeddings
doc_embs = nomic.embed(documents)
query_emb = nomic.embed(query)[0]

# Find most similar documents
top_results = find_most_similar(query_emb, doc_embs, top_k=3)
print(f"Query: {query}")
print("\nTop matching documents:")
for result in top_results:
    idx = result['index']
    sim = result['similarity']
    print(f"  {sim:.4f} - {documents[idx]}")

# ============================================
# EXAMPLE 7: Compare models
# ============================================
print("\n" + "=" * 60)
print("EXAMPLE 7: Compare models")
print("=" * 60)

test_texts = ["The cat sat on the mat", "Dogs are loyal pets"]

nomic_embs = nomic.embed(test_texts)
qwen_embs = qwen.embed(test_texts)

comparison_df = compare_models(test_texts, nomic_embs, qwen_embs)
print(comparison_df.to_string())

# ============================================
# EXAMPLE 8: Verification
# ============================================
print("\n" + "=" * 60)
print("EXAMPLE 8: Verification")
print("=" * 60)

# Verify normalization
nomic_verify = nomic.verify_normalization(["Test text 1", "Test text 2"])
qwen_verify = qwen.verify_normalization(["Test text 1", "Test text 2"])

print(f"Nomic is normalized: {nomic_verify['is_normalized']}")
print(f"  Norm stats: {nomic_verify['norm_stats']}")
print(f"Qwen is normalized: {qwen_verify['is_normalized']}")
print(f"  Norm stats: {qwen_verify['norm_stats']}")