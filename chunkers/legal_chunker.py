"""
Legal document chunker for hierarchical legal texts (Penal Codes, Laws, etc.)
"""
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LegalChunk:
    """Represents a legal text chunk with legal hierarchy"""
    text: str
    chunk_id: str
    source_file: str
    legal_hierarchy: Dict[str, str] = field(default_factory=dict)
    article_numbers: List[str] = field(default_factory=list)
    start_line: int = 0
    end_line: int = 0
    content_type: str = 'unknown'
    has_footnotes: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class LegalDocumentChunker:
    """
    Specialized chunker for legal documents with hierarchical structure
    """
    
    def __init__(
        self,
        chunk_by_article: bool = True,
        max_chunk_size: int = 2000,
        min_chunk_size: int = 200,
        include_footnotes: bool = True,
        preserve_hierarchy: bool = True
    ):
        self.chunk_by_article = chunk_by_article
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.include_footnotes = include_footnotes
        self.preserve_hierarchy = preserve_hierarchy
        
        # Enhanced patterns for legal documents
        self.patterns = {
            # Article patterns - handles various formats
            'article': re.compile(
                r'^(?:Article|Art\.?)\s+(\d+(?:[-\s]*[A-Za-z0-9]+)?|premier|première|1er)',
                re.IGNORECASE
            ),
            # Hierarchical patterns
            'livre': re.compile(r'^LIVRE\s+([IVXLCDM]+|\d+)', re.IGNORECASE),
            'titre': re.compile(r'^TITRE\s+([IVXLCDM]+|\d+)', re.IGNORECASE),
            'chapitre': re.compile(r'^CHAPITRE\s+([IVXLCDM]+|\d+)', re.IGNORECASE),
            'section': re.compile(r'^SECTION\s+([IVXLCDM]+|\d+)', re.IGNORECASE),
            'dahir': re.compile(r'^DAHIR\s+N°', re.IGNORECASE),
            'preface': re.compile(r'^(?:PREFACE|PRÉFACE)', re.IGNORECASE),
            'footnote': re.compile(r'\[\d+\]'),
            # Page numbers
            'page_number': re.compile(r'^-?\s*\d+\s*-?$'),
            # Table of contents
            'toc': re.compile(r'^TABLE\s+DES\s+MATIERES', re.IGNORECASE),
        }
    
    def chunk_file(self, file_path: str) -> List[LegalChunk]:
        """Chunk a legal document file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return self.chunk_content(content, file_path)
    
    def chunk_content(self, content: str, file_path: str) -> List[LegalChunk]:
        """Chunk legal document content"""
        lines = content.split('\n')
        
        # First pass: identify structure
        structure = self._analyze_structure(lines)
        
        if self.chunk_by_article:
            chunks = self._chunk_by_article(lines, file_path, structure)
        else:
            chunks = self._chunk_by_section(lines, file_path)
        
        # Post-process chunks
        chunks = self._filter_empty_chunks(chunks)
        chunks = self._merge_small_chunks(chunks)
        chunks = self._add_metadata(chunks)
        
        return chunks
    
    def _analyze_structure(self, lines: List[str]) -> Dict[str, Any]:
        """Analyze document structure to find patterns"""
        structure = {
            'has_articles': False,
            'article_positions': [],
            'hierarchy_positions': [],
            'total_lines': len(lines)
        }
        
        for i, line in enumerate(lines):
            if self.patterns['article'].search(line):
                structure['has_articles'] = True
                structure['article_positions'].append(i)
            
            if any(pattern.search(line) for pattern in [
                self.patterns['livre'], self.patterns['titre'],
                self.patterns['chapitre'], self.patterns['section']
            ]):
                structure['hierarchy_positions'].append(i)
        
        return structure
    
    def _chunk_by_article(self, lines: List[str], file_path: str, structure: Dict[str, Any]) -> List[LegalChunk]:
        """Chunk by article with improved detection"""
        chunks = []
        current_lines = []
        current_hierarchy = {}
        current_article_numbers = []
        start_line = 0
        in_toc = False
        in_preface = False
        
        # Track current hierarchy
        current_livre = ''
        current_titre = ''
        current_chapitre = ''
        current_section = ''
        
        for i, line in enumerate(lines):
            # Skip empty lines at start
            if not line.strip() and not current_lines:
                continue
            
            # Check for TOC
            if self.patterns['toc'].search(line):
                in_toc = True
                if current_lines:
                    chunks.append(self._create_chunk(
                        lines=current_lines,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=i-1,
                        hierarchy=current_hierarchy,
                        article_numbers=current_article_numbers
                    ))
                    current_lines = []
                    current_article_numbers = []
                continue
            
            # Check for preface
            if self.patterns['preface'].search(line):
                in_preface = True
                if current_lines:
                    chunks.append(self._create_chunk(
                        lines=current_lines,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=i-1,
                        hierarchy=current_hierarchy,
                        article_numbers=current_article_numbers
                    ))
                    current_lines = []
                    current_article_numbers = []
                current_lines.append(line)
                start_line = i
                continue
            
            # Check for hierarchy headers
            livre_match = self.patterns['livre'].search(line)
            if livre_match:
                current_livre = livre_match.group(1)
                current_hierarchy['livre'] = current_livre
                if current_lines:
                    chunks.append(self._create_chunk(
                        lines=current_lines,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=i-1,
                        hierarchy=current_hierarchy,
                        article_numbers=current_article_numbers
                    ))
                    current_lines = []
                    current_article_numbers = []
                current_lines.append(line)
                start_line = i
                continue
            
            titre_match = self.patterns['titre'].search(line)
            if titre_match:
                current_titre = titre_match.group(1)
                current_hierarchy['titre'] = current_titre
                if current_lines:
                    chunks.append(self._create_chunk(
                        lines=current_lines,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=i-1,
                        hierarchy=current_hierarchy,
                        article_numbers=current_article_numbers
                    ))
                    current_lines = []
                    current_article_numbers = []
                current_lines.append(line)
                start_line = i
                continue
            
            chapitre_match = self.patterns['chapitre'].search(line)
            if chapitre_match:
                current_chapitre = chapitre_match.group(1)
                current_hierarchy['chapitre'] = current_chapitre
                if current_lines:
                    chunks.append(self._create_chunk(
                        lines=current_lines,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=i-1,
                        hierarchy=current_hierarchy,
                        article_numbers=current_article_numbers
                    ))
                    current_lines = []
                    current_article_numbers = []
                current_lines.append(line)
                start_line = i
                continue
            
            section_match = self.patterns['section'].search(line)
            if section_match:
                current_section = section_match.group(1)
                current_hierarchy['section'] = current_section
                if current_lines:
                    chunks.append(self._create_chunk(
                        lines=current_lines,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=i-1,
                        hierarchy=current_hierarchy,
                        article_numbers=current_article_numbers
                    ))
                    current_lines = []
                    current_article_numbers = []
                current_lines.append(line)
                start_line = i
                continue
            
            # Check for article
            article_match = self.patterns['article'].search(line)
            if article_match:
                # Save previous chunk if it has content
                if current_lines:
                    # Check if previous chunk is a heading or actual content
                    chunks.append(self._create_chunk(
                        lines=current_lines,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=i-1,
                        hierarchy=current_hierarchy,
                        article_numbers=current_article_numbers
                    ))
                    current_lines = []
                    current_article_numbers = []
                
                # Start new article
                article_num = article_match.group(1)
                current_article_numbers = [article_num]
                current_lines.append(line)
                start_line = i
                continue
            
            # Skip page numbers and separators
            if self.patterns['page_number'].search(line.strip()):
                continue
            
            # Skip TOC lines after TOC started
            if in_toc:
                continue
            
            # Regular content
            if line.strip():
                current_lines.append(line)
        
        # Save last chunk
        if current_lines:
            chunks.append(self._create_chunk(
                lines=current_lines,
                file_path=file_path,
                start_line=start_line,
                end_line=len(lines)-1,
                hierarchy=current_hierarchy,
                article_numbers=current_article_numbers
            ))
        
        return chunks
    
    def _chunk_by_section(self, lines: List[str], file_path: str) -> List[LegalChunk]:
        """Chunk by section (group articles under same section)"""
        chunks = []
        current_chunk = []
        current_hierarchy = {}
        current_article_numbers = []
        current_size = 0
        start_line = 0
        
        for i, line in enumerate(lines):
            # Check for section headers
            section_match = self.patterns['section'].search(line)
            chapitre_match = self.patterns['chapitre'].search(line)
            titre_match = self.patterns['titre'].search(line)
            livre_match = self.patterns['livre'].search(line)
            
            # Update hierarchy
            if livre_match:
                current_hierarchy['livre'] = livre_match.group(1)
            if titre_match:
                current_hierarchy['titre'] = titre_match.group(1)
            if chapitre_match:
                current_hierarchy['chapitre'] = chapitre_match.group(1)
            if section_match:
                current_hierarchy['section'] = section_match.group(1)
            
            # Check for new section
            if section_match:
                if current_chunk:
                    chunk = self._create_chunk(
                        lines=current_chunk,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=i-1,
                        hierarchy=current_hierarchy,
                        article_numbers=current_article_numbers
                    )
                    chunks.append(chunk)
                    current_chunk = []
                    current_article_numbers = []
                current_chunk.append(line)
                start_line = i
                continue
            
            # Check for article
            article_match = self.patterns['article'].search(line)
            if article_match:
                current_article_numbers.append(article_match.group(1))
            
            # Check if we need to split due to size
            line_size = len(line)
            if current_size + line_size > self.max_chunk_size and current_chunk:
                chunk = self._create_chunk(
                    lines=current_chunk,
                    file_path=file_path,
                    start_line=start_line,
                    end_line=i-1,
                    hierarchy=current_hierarchy,
                    article_numbers=current_article_numbers
                )
                chunks.append(chunk)
                current_chunk = [line]
                current_size = line_size
                start_line = i
            else:
                current_chunk.append(line)
                current_size += line_size
        
        # Save last chunk
        if current_chunk:
            chunk = self._create_chunk(
                lines=current_chunk,
                file_path=file_path,
                start_line=start_line,
                end_line=len(lines)-1,
                hierarchy=current_hierarchy,
                article_numbers=current_article_numbers
            )
            chunks.append(chunk)
        
        return chunks
    
    def _create_chunk(
        self,
        lines: List[str],
        file_path: str,
        start_line: int,
        end_line: int,
        hierarchy: Dict[str, str],
        article_numbers: List[str]
    ) -> LegalChunk:
        """Create a LegalChunk object"""
        text = '\n'.join(lines).strip()
        
        if not text:
            # Return a minimal chunk for empty text
            return LegalChunk(
                text="",
                chunk_id=f"{Path(file_path).stem}_{start_line}",
                source_file=file_path,
                legal_hierarchy=hierarchy.copy(),
                article_numbers=article_numbers.copy(),
                start_line=start_line,
                end_line=end_line,
                content_type='empty',
                has_footnotes=False,
                metadata={'char_count': 0, 'word_count': 0, 'line_count': 0}
            )
        
        # Determine content type
        content_type = 'article' if article_numbers else 'section_header'
        if not hierarchy and not article_numbers:
            first_100 = text[:100].upper()
            if 'PREFACE' in first_100 or 'PRÉFACE' in first_100:
                content_type = 'preface'
            elif 'DAHIR' in first_100:
                content_type = 'dahir'
            elif 'TABLE DES MATIERES' in first_100 or 'TABLE DES MATIÈRES' in first_100:
                content_type = 'toc'
        
        # Generate chunk ID
        chunk_id = f"{Path(file_path).stem}_{start_line}_{end_line}"
        
        return LegalChunk(
            text=text,
            chunk_id=chunk_id,
            source_file=file_path,
            legal_hierarchy=hierarchy.copy(),
            article_numbers=article_numbers.copy(),
            start_line=start_line,
            end_line=end_line,
            content_type=content_type,
            has_footnotes=bool(self.patterns['footnote'].search(text)),
            metadata={
                'char_count': len(text),
                'word_count': len(text.split()),
                'line_count': len(lines),
                'hierarchy_str': ' > '.join([f"{k}:{v}" for k, v in hierarchy.items() if v])
            }
        )
    
    def _filter_empty_chunks(self, chunks: List[LegalChunk]) -> List[LegalChunk]:
        """Remove empty chunks"""
        return [chunk for chunk in chunks if chunk.text.strip()]
    
    def _merge_small_chunks(self, chunks: List[LegalChunk]) -> List[LegalChunk]:
        """Merge small chunks with previous/next chunks"""
        if len(chunks) <= 1:
            return chunks
        
        merged = []
        for chunk in chunks:
            if not merged:
                merged.append(chunk)
                continue
            
            last = merged[-1]
            # Check if last chunk is too small and is in same section
            if (len(last.text) < self.min_chunk_size and 
                last.content_type != 'preface' and
                last.content_type != 'dahir'):
                # Merge
                merged[-1] = LegalChunk(
                    text=last.text + '\n\n' + chunk.text,
                    chunk_id=f"{last.chunk_id}_{chunk.chunk_id}",
                    source_file=last.source_file,
                    legal_hierarchy=last.legal_hierarchy or chunk.legal_hierarchy,
                    article_numbers=last.article_numbers + chunk.article_numbers,
                    start_line=last.start_line,
                    end_line=chunk.end_line,
                    content_type=last.content_type or chunk.content_type,
                    has_footnotes=last.has_footnotes or chunk.has_footnotes,
                    metadata={
                        'char_count': len(last.text) + len(chunk.text),
                        'word_count': len(last.text.split()) + len(chunk.text.split()),
                        'line_count': last.metadata.get('line_count', 0) + chunk.metadata.get('line_count', 0),
                        'hierarchy_str': last.metadata.get('hierarchy_str', '') or chunk.metadata.get('hierarchy_str', '')
                    }
                )
            else:
                merged.append(chunk)
        
        return merged
    
    def _add_metadata(self, chunks: List[LegalChunk]) -> List[LegalChunk]:
        """Add additional metadata to chunks"""
        for i, chunk in enumerate(chunks):
            chunk.metadata['chunk_index'] = i
            chunk.metadata['total_chunks'] = len(chunks)
            chunk.metadata['has_cross_references'] = bool(re.search(r'article\s+\d+', chunk.text, re.IGNORECASE))
            chunk.metadata['has_footnote_references'] = chunk.has_footnotes
            chunk.metadata['article_count'] = len(chunk.article_numbers)
        
        return chunks
    
    def get_chunk_statistics(self, chunks: List[LegalChunk]) -> Dict[str, Any]:
        """Get statistics about the chunks"""
        if not chunks:
            return {}
        
        return {
            'total_chunks': len(chunks),
            'avg_chunk_size': sum(len(c.text) for c in chunks) / len(chunks),
            'min_chunk_size': min(len(c.text) for c in chunks),
            'max_chunk_size': max(len(c.text) for c in chunks),
            'chunk_types': {
                'preface': sum(1 for c in chunks if c.content_type == 'preface'),
                'dahir': sum(1 for c in chunks if c.content_type == 'dahir'),
                'article': sum(1 for c in chunks if c.content_type == 'article'),
                'section_header': sum(1 for c in chunks if c.content_type == 'section_header'),
                'toc': sum(1 for c in chunks if c.content_type == 'toc'),
                'other': sum(1 for c in chunks if c.content_type not in ['preface', 'dahir', 'article', 'section_header', 'toc'])
            },
            'hierarchy_breakdown': {
                level: len(set(c.legal_hierarchy.get(level, '') for c in chunks if c.legal_hierarchy.get(level)))
                for level in ['livre', 'titre', 'chapitre', 'section']
            },
            'total_articles': sum(len(c.article_numbers) for c in chunks)
        }


# Convenience function
def chunk_legal_document(
    file_path: str,
    chunk_by_article: bool = True,
    max_chunk_size: int = 2000,
    min_chunk_size: int = 200,
    include_footnotes: bool = True
) -> List[LegalChunk]:
    """
    Quick function to chunk a legal document
    
    Args:
        file_path: Path to legal document
        chunk_by_article: Keep articles together
        max_chunk_size: Maximum chunk size
        min_chunk_size: Minimum chunk size
        include_footnotes: Include footnotes in chunks
    
    Returns:
        List of LegalChunk objects
    """
    chunker = LegalDocumentChunker(
        chunk_by_article=chunk_by_article,
        max_chunk_size=max_chunk_size,
        min_chunk_size=min_chunk_size,
        include_footnotes=include_footnotes
    )
    return chunker.chunk_file(file_path)