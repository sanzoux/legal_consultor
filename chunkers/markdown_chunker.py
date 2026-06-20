"""
Markdown chunker with intelligent splitting
"""
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import hashlib


@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    text: str
    chunk_id: str
    source_file: str
    start_line: int
    end_line: int
    heading_path: List[str]  # Hierarchy of headings
    chunk_index: int
    total_chunks: int
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)


class MarkdownChunker:
    """
    Intelligent markdown chunker that preserves structure
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
        respect_headings: bool = True,
        include_metadata: bool = True
    ):
        """
        Args:
            chunk_size: Target size of each chunk in characters
            chunk_overlap: Overlap between chunks
            min_chunk_size: Minimum chunk size (smaller chunks will be merged)
            respect_headings: Keep heading hierarchy when splitting
            include_metadata: Include metadata in output
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.respect_headings = respect_headings
        self.include_metadata = include_metadata
        
        # Heading patterns
        self.heading_patterns = [
            (r'^# (.+)$', 1),      # H1
            (r'^## (.+)$', 2),     # H2
            (r'^### (.+)$', 3),    # H3
            (r'^#### (.+)$', 4),   # H4
            (r'^##### (.+)$', 5),  # H5
            (r'^###### (.+)$', 6), # H6
        ]
    
    def chunk_file(
        self,
        file_path: str,
        content: Optional[str] = None,
        chunk_size: Optional[int] = None
    ) -> List[Chunk]:
        """
        Chunk a markdown file
        
        Args:
            file_path: Path to the markdown file
            content: Optional file content (if not provided, read from file)
            chunk_size: Override default chunk size
        
        Returns:
            List of Chunk objects
        """
        if content is None:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        
        if chunk_size is None:
            chunk_size = self.chunk_size
        
        # Split content into sections
        sections = self._split_by_headings(content)
        
        # Process each section
        chunks = []
        for section in sections:
            section_chunks = self._chunk_section(
                section,
                file_path,
                chunk_size
            )
            chunks.extend(section_chunks)
        
        # Merge small chunks
        chunks = self._merge_small_chunks(chunks)
        
        # Update indices
        total_chunks = len(chunks)
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i
            chunk.total_chunks = total_chunks
        
        return chunks
    
    def _split_by_headings(self, content: str) -> List[Dict[str, Any]]:
        """
        Split content by markdown headings
        """
        lines = content.split('\n')
        sections = []
        current_section = {
            'heading_level': 0,
            'heading_text': '',
            'heading_path': [],
            'content': [],
            'start_line': 0
        }
        
        current_line = 0
        heading_stack = []
        
        for i, line in enumerate(lines):
            heading_match = self._is_heading(line)
            
            if heading_match:
                # Save previous section if it has content
                if current_section['content']:
                    current_section['end_line'] = i - 1
                    sections.append(current_section)
                
                level, text = heading_match
                
                # Update heading stack
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                
                # Start new section
                current_section = {
                    'heading_level': level,
                    'heading_text': text,
                    'heading_path': [h[1] for h in heading_stack],
                    'content': [],
                    'start_line': i
                }
            else:
                current_section['content'].append(line)
            
            current_line = i
        
        # Save final section
        if current_section['content']:
            current_section['end_line'] = len(lines) - 1
            sections.append(current_section)
        
        return sections
    
    def _is_heading(self, line: str) -> Optional[tuple]:
        """
        Check if line is a markdown heading and return (level, text)
        """
        for pattern, level in self.heading_patterns:
            match = re.match(pattern, line.strip())
            if match:
                return (level, match.group(1))
        return None
    
    def _chunk_section(
        self,
        section: Dict[str, Any],
        file_path: str,
        chunk_size: int
    ) -> List[Chunk]:
        """
        Chunk a single section with overlap
        """
        content = '\n'.join(section['content']).strip()
        
        if not content:
            return []
        
        chunks = []
        content_lines = section['content']
        
        # If content is short enough, keep as one chunk
        if len(content) <= chunk_size:
            chunk = self._create_chunk(
                text=content,
                source_file=file_path,
                start_line=section['start_line'],
                end_line=section['end_line'],
                heading_path=section['heading_path'],
                chunk_index=0,
                total_chunks=1
            )
            return [chunk]
        
        # Split by paragraphs first
        paragraphs = self._split_by_paragraphs(content)
        
        current_chunk = []
        current_size = 0
        chunk_index = 0
        
        for para in paragraphs:
            para_size = len(para)
            
            if current_size + para_size <= chunk_size:
                current_chunk.append(para)
                current_size += para_size
            else:
                # Save current chunk
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    chunk = self._create_chunk(
                        text=chunk_text,
                        source_file=file_path,
                        start_line=section['start_line'],
                        end_line=section['end_line'],
                        heading_path=section['heading_path'],
                        chunk_index=chunk_index,
                        total_chunks=0  # Will be updated later
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                # Start new chunk with overlap
                overlap = self._get_overlap(current_chunk)
                current_chunk = overlap + [para]
                current_size = sum(len(p) for p in current_chunk)
        
        # Save final chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunk = self._create_chunk(
                text=chunk_text,
                source_file=file_path,
                start_line=section['start_line'],
                end_line=section['end_line'],
                heading_path=section['heading_path'],
                chunk_index=chunk_index,
                total_chunks=0
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_by_paragraphs(self, text: str) -> List[str]:
        """
        Split text into paragraphs (separated by empty lines)
        """
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _get_overlap(self, chunks: List[str]) -> List[str]:
        """
        Get overlapping content for the next chunk
        """
        if not chunks:
            return []
        
        overlap = []
        overlap_size = 0
        
        for chunk in reversed(chunks):
            chunk_size = len(chunk)
            if overlap_size + chunk_size <= self.chunk_overlap:
                overlap.append(chunk)
                overlap_size += chunk_size
            else:
                # Add partial chunk
                remaining = self.chunk_overlap - overlap_size
                if remaining > 50:  # Only add if meaningful
                    partial = chunk[-remaining:]
                    overlap.append(partial)
                    overlap_size += remaining
                break
        
        return list(reversed(overlap))
    
    def _create_chunk(
        self,
        text: str,
        source_file: str,
        start_line: int,
        end_line: int,
        heading_path: List[str],
        chunk_index: int,
        total_chunks: int
    ) -> Chunk:
        """
        Create a Chunk object with metadata
        """
        # Generate chunk ID
        content_hash = hashlib.md5(text.encode()).hexdigest()[:8]
        chunk_id = f"{source_file.replace('/', '_')}_{chunk_index}_{content_hash}"
        
        return Chunk(
            text=text,
            chunk_id=chunk_id,
            source_file=source_file,
            start_line=start_line,
            end_line=end_line,
            heading_path=heading_path,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            metadata={
                'char_count': len(text),
                'word_count': len(text.split()),
                'heading_depth': len(heading_path),
                'has_code': bool(re.search(r'```', text)),
                'has_tables': bool(re.search(r'\|.*\|', text))
            }
        )
    
    def _merge_small_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Merge chunks that are too small
        """
        if not chunks:
            return chunks
        
        merged = []
        current_chunk = None
        
        for chunk in chunks:
            if current_chunk is None:
                current_chunk = chunk
                continue
            
            # If current chunk is too small, merge with next
            if len(current_chunk.text) < self.min_chunk_size:
                combined_text = current_chunk.text + '\n\n' + chunk.text
                current_chunk.text = combined_text
                current_chunk.metadata['char_count'] = len(combined_text)
                current_chunk.metadata['word_count'] = len(combined_text.split())
                current_chunk.end_line = chunk.end_line
            else:
                merged.append(current_chunk)
                current_chunk = chunk
        
        if current_chunk:
            merged.append(current_chunk)
        
        return merged
    
    def chunk_multiple_files(
        self,
        file_paths: List[str],
        chunk_size: Optional[int] = None
    ) -> Dict[str, List[Chunk]]:
        """
        Chunk multiple files
        
        Returns:
            Dictionary mapping file paths to list of chunks
        """
        results = {}
        for file_path in file_paths:
            results[file_path] = self.chunk_file(file_path, chunk_size=chunk_size)
        return results


# Convenience function
def chunk_markdown(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    **kwargs
) -> List[Chunk]:
    """
    Quick function to chunk a markdown file
    
    Args:
        file_path: Path to markdown file
        chunk_size: Target chunk size
        chunk_overlap: Overlap between chunks
        **kwargs: Additional arguments for MarkdownChunker
    
    Returns:
        List of chunks
    """
    chunker = MarkdownChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        **kwargs
    )
    return chunker.chunk_file(file_path)