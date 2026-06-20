"""
Markdown processor that chunks and embeds markdown files
"""
import os
import json
import pickle
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np
from datetime import datetime

from ..legal_chunker.markdown_chunker import MarkdownChunker, Chunk
from ..embedders import NomicEmbedder, QwenEmbedder
from ..utils.helpers import cosine_similarity


class MarkdownProcessor:
    """
    Complete markdown processing pipeline: load, chunk, embed
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        model: str = 'nomic',  # 'nomic' or 'qwen'
        output_dir: str = 'data/output'
    ):
        """
        Args:
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
            model: Embedding model to use ('nomic' or 'qwen')
            output_dir: Directory to save outputs
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_name = model
        
        # Initialize chunker
        self.chunker = MarkdownChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Initialize embedder
        if model == 'nomic':
            self.embedder = NomicEmbedder()
        elif model == 'qwen':
            self.embedder = QwenEmbedder()
        else:
            raise ValueError(f"Model must be 'nomic' or 'qwen', got '{model}'")
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / 'chunks').mkdir(exist_ok=True)
        (self.output_dir / 'embeddings').mkdir(exist_ok=True)
        (self.output_dir / 'processed').mkdir(exist_ok=True)
    
    def process_file(
        self,
        file_path: Union[str, Path],
        save_outputs: bool = True
    ) -> Dict[str, Any]:
        """
        Process a single markdown file: chunk and embed
        
        Args:
            file_path: Path to markdown file
            save_outputs: Save chunks and embeddings to disk
        
        Returns:
            Dictionary with chunks, embeddings, and metadata
        """
        file_path = Path(file_path)
        
        # Read file
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Chunk
        chunks = self.chunker.chunk_file(str(file_path), content)
        
        if not chunks:
            return {
                'file': str(file_path),
                'chunks': [],
                'embeddings': [],
                'metadata': {'error': 'No chunks generated'}
            }
        
        # Embed chunks
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed(chunk_texts, return_numpy=True)
        
        # Prepare result
        result = {
            'file': str(file_path),
            'chunks': chunks,
            'embeddings': embeddings,
            'metadata': {
                'num_chunks': len(chunks),
                'chunk_size': self.chunk_size,
                'chunk_overlap': self.chunk_overlap,
                'model': self.model_name,
                'embedding_dimension': len(embeddings[0]) if embeddings else 0,
                'total_chars': len(content),
                'timestamp': datetime.now().isoformat()
            }
        }
        
        # Save outputs
        if save_outputs:
            self._save_results(result)
        
        return result
    
    def process_directory(
        self,
        directory: Union[str, Path],
        pattern: str = '*.md',
        recursive: bool = True,
        save_outputs: bool = True
    ) -> Dict[str, Any]:
        """
        Process all markdown files in a directory
        
        Args:
            directory: Directory containing markdown files
            pattern: File pattern to match
            recursive: Search subdirectories
            save_outputs: Save outputs to disk
        
        Returns:
            Dictionary with all results
        """
        directory = Path(directory)
        
        # Find all markdown files
        if recursive:
            files = list(directory.rglob(pattern))
        else:
            files = list(directory.glob(pattern))
        
        if not files:
            print(f"No markdown files found in {directory}")
            return {'files': [], 'results': {}}
        
        print(f"Found {len(files)} markdown files")
        
        results = {}
        all_chunks = []
        all_embeddings = []
        
        for i, file_path in enumerate(files, 1):
            print(f"Processing {i}/{len(files)}: {file_path.name}")
            
            try:
                result = self.process_file(file_path, save_outputs=False)
                results[str(file_path)] = result
                
                # Collect all chunks and embeddings for combined processing
                all_chunks.extend(result['chunks'])
                all_embeddings.extend(result['embeddings'])
                
            except Exception as e:
                print(f"  Error processing {file_path}: {e}")
                results[str(file_path)] = {'error': str(e)}
        
        # Combined results
        combined_result = {
            'files': [str(f) for f in files],
            'results': results,
            'total_chunks': len(all_chunks),
            'total_embeddings': len(all_embeddings),
            'metadata': {
                'num_files': len(files),
                'model': self.model_name,
                'embedding_dimension': len(all_embeddings[0]) if all_embeddings else 0,
                'timestamp': datetime.now().isoformat()
            }
        }
        
        # Save combined results
        if save_outputs:
            self._save_combined_results(combined_result)
        
        return combined_result
    
    def _save_results(self, result: Dict[str, Any]):
        """Save individual file results"""
        file_name = Path(result['file']).stem
        base_path = self.output_dir / 'processed' / file_name
        
        # Save chunks as JSON
        chunks_path = base_path.with_suffix('.chunks.json')
        chunks_data = [
            {
                'chunk_id': chunk.chunk_id,
                'text': chunk.text,
                'source_file': chunk.source_file,
                'heading_path': chunk.heading_path,
                'chunk_index': chunk.chunk_index,
                'metadata': chunk.metadata
            }
            for chunk in result['chunks']
        ]
        
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(chunks_data, f, indent=2, ensure_ascii=False)
        
        # Save embeddings
        embeddings_path = base_path.with_suffix('.embeddings.npy')
        embeddings_array = np.array(result['embeddings'])
        np.save(embeddings_path, embeddings_array)
        
        # Save metadata
        metadata_path = base_path.with_suffix('.metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(result['metadata'], f, indent=2)
    
    def _save_combined_results(self, combined_result: Dict[str, Any]):
        """Save combined results"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base_path = self.output_dir / 'processed' / f'combined_{timestamp}'
        
        # Save summary
        summary_path = base_path.with_suffix('.summary.json')
        summary = {
            'num_files': combined_result['metadata']['num_files'],
            'total_chunks': combined_result['total_chunks'],
            'model': combined_result['metadata']['model'],
            'timestamp': combined_result['metadata']['timestamp']
        }
        
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        
        # Save all chunks to a single file
        all_chunks = []
        for file_path, result in combined_result['results'].items():
            if 'chunks' in result:
                for chunk in result['chunks']:
                    all_chunks.append({
                        'source_file': file_path,
                        'chunk_id': chunk.chunk_id,
                        'text': chunk.text,
                        'heading_path': chunk.heading_path,
                        'chunk_index': chunk.chunk_index
                    })
        
        chunks_path = self.output_dir / 'chunks' / f'all_chunks_{timestamp}.json'
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    
    def search(
        self,
        query: str,
        chunks: List[Chunk],
        embeddings: List[np.ndarray],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search through chunks using a query
        
        Args:
            query: Search query
            chunks: List of chunks
            embeddings: Corresponding embeddings
            top_k: Number of top results to return
        
        Returns:
            List of search results with scores
        """
        # Embed query
        query_embedding = self.embedder.embed(query, return_numpy=True)[0]
        
        # Calculate similarities
        similarities = []
        for i, emb in enumerate(embeddings):
            sim = cosine_similarity(query_embedding, emb)
            similarities.append((i, sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Get top results
        results = []
        for i, sim in similarities[:top_k]:
            results.append({
                'chunk_id': chunks[i].chunk_id,
                'text': chunks[i].text,
                'source_file': chunks[i].source_file,
                'heading_path': chunks[i].heading_path,
                'similarity': float(sim),
                'metadata': chunks[i].metadata
            })
        
        return results


# Convenience function
def process_markdown_file(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    model: str = 'nomic',
    output_dir: str = 'data/output'
) -> Dict[str, Any]:
    """
    Quick function to process a markdown file
    
    Args:
        file_path: Path to markdown file
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        model: Embedding model ('nomic' or 'qwen')
        output_dir: Output directory
    
    Returns:
        Processed results
    """
    processor = MarkdownProcessor(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model=model,
        output_dir=output_dir
    )
    return processor.process_file(file_path)