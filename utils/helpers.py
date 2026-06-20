"""
Helper utilities for embeddings
"""
import numpy as np
from typing import List, Dict, Any, Optional
import pandas as pd


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity between two embeddings"""
    if len(emb1) != len(emb2):
        raise ValueError("Embeddings must have same dimension")
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))


def batch_similarities(embeddings: List[np.ndarray], query: np.ndarray) -> List[float]:
    """Compute similarities between a query and a list of embeddings"""
    return [cosine_similarity(query, emb) for emb in embeddings]


def find_most_similar(
    query_embedding: np.ndarray,
    embeddings: List[np.ndarray],
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """Find top-k most similar embeddings"""
    similarities = batch_similarities(embeddings, query_embedding)
    indices = np.argsort(similarities)[::-1][:top_k]
    
    return [
        {'index': i, 'similarity': similarities[i]}
        for i in indices
    ]


def compare_models(
    texts: List[str],
    model1_embeddings: List[np.ndarray],
    model2_embeddings: List[np.ndarray]
) -> pd.DataFrame:
    """Compare embeddings from two models"""
    if len(model1_embeddings) != len(model2_embeddings):
        raise ValueError("Embeddings lists must have same length")
    
    differences = []
    for i, (emb1, emb2) in enumerate(zip(model1_embeddings, model2_embeddings)):
        diff = np.linalg.norm(emb1 - emb2)
        similarities = cosine_similarity(emb1, emb2)
        differences.append({
            'text_index': i,
            'euclidean_distance': diff,
            'cosine_similarity': similarities,
            'dim1': len(emb1),
            'dim2': len(emb2)
        })
    
    return pd.DataFrame(differences)


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Normalize an embedding to unit length"""
    norm = np.linalg.norm(embedding)
    if norm > 0:
        return embedding / norm
    return embedding