## First analysis
- The atomic unit of legal meaning here is the Article
- Article numbers aren't all plain integers either — there's Article premier, hyphenated sub-articles (218-1, 503-2-1), and even dotted ones (448.1...448.14 for traite des êtres humains
- The hierarchy headers (LIVRE, TITRE, CHAPITRE, SECTION) carry context a query like "peine pour viol" needs to find Article 486 — so that breadcrumb needs to be embedded inside the chunk text, not just stored as metadata.
- the raw text has page-number noise

## Features
- Atomic Unit: The ARTICLE is the smallest meaningful unit
- Context Preservation: Each chunk includes its full hierarchy
- Legal Intelligence: Extracts footnotes, cross-references, and repeal status

## Chunking pipeline 

```
Input Document
    ↓
[Format Detection]
    ├── Markdown → Convert to plaintext
    └── Plaintext → Normalize
    ↓
[OCR Noise Removal]
    ├── Strip page numbers (best-effort)
    ├── Remove "picture omitted" placeholders
    └── Clean extraction artifacts
    ↓
[Document Zoning]
    ├── Preface (prose chunking)
    ├── Dahir/Promulgation (article parsing)
    └── Code Body (article parsing)
    ↓
[Footnote Extraction]
    ├── Identify footnote markers
    └── Attribute to articles (best-effort)
    ↓
[Article Parsing]
    ├── Track hierarchy state
    ├── Identify article boundaries
    └── Build enriched chunks
    ↓
[Output]
    └── JSONL with metadata and embedding text
```

## Structure Recognition
The chunker identifies these hierarchical markers:

```
LIVRE [number] [name]
  TITRE [number] [name]
    CHAPITRE [number] [name]
      SECTION [number] [name]
        Article [number]
        Article premier
        Article [number]-[subnumber]
        Articles [start] à [end]  (range headers)
```

## Data Model

Each chunk contains:

| Field              | Description               | Example                                                        |
| ------------------ | ------------------------- | -------------------------------------------------------------- |
| `chunk_id`         | Unique identifier         | `code:art-218-1`                                               |
| `source`           | Document zone             | `code`, `preface`, `dahir_approbation`                         |
| `livre`            | Book hierarchy            | `Livre Premier Des Peines`                                     |
| `titre`            | Title hierarchy           | `Titre Premier Des Peines`                                     |
| `chapitre`         | Chapter hierarchy         | `Chapitre Premier Bis Le Terrorisme`                           |
| `section`          | Section hierarchy         | `Section I De La Coalition`                                    |
| `article_number`   | Article identifier        | `218-1`                                                        |
| `article_label`    | Display label             | `Article 218-1`                                                |
| `raw_text`         | Original article text     | `Constituent des actes de terrorisme...`                       |
| `embedding_text`   | Text for vector embedding | `Code Pénal > Livre Premier > Article 218-1\n\nConstituent...` |
| `notes`            | Extracted footnotes       | `[21] Les dispositions...`                                     |
| `cross_references` | Cited articles            | `["69", "756"]`                                                |
| `is_abrogated`     | Repeal status             | `false`                                                        |
| `word_count`       | Word count                | `45`                                                           |

## Requirements

- No external dependencies 

## CommandLine interface

```
# Process a markdown file
python legal_code_chunker.py code_penal.md -f markdown

# Process a plain text file with auto-detection
python legal_code_chunker.py code_penal.txt

# Force plaintext mode on a markdown file (uses legacy parser)
python legal_code_chunker.py code_penal.md -f plaintext

# Specify custom title and output
python legal_code_chunker.py code_penal.md \
    -f markdown \
    -t "Code Pénal Marocain" \
    -o ./output/chunks.jsonl
```

## Abrogation Detection
Currently scans only the first 300 characters of each article and its footnotes. Some articles may mention abrogation later in the text.


## Running the embedder

the embedder uses two model initially
```
uv run python -u run_embedder.py --embedder <qwen,nomic> --file <chunks.jsonl> --recreate
```
### start the embedder in the background
```
nohup uv run python -u run_embedder.py --embedder qwen --file data/chunks/code_penal_chunks.jsonl --recreate > embedder.log 2>&1 &
```