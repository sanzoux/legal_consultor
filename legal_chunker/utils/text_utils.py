"""
Text normalization and OCR noise removal utilities.
"""

import re

# OCR cleanup patterns
_DASH_CHARS = ["\u2013", "\u2014", "\u2010", "\u2011"]

_OCR_FIXES = [
    (re.compile(r"CHAPITR\s+E\b"), "CHAPITRE"),
    (re.compile(r"\bSECTION\s{2,}"), "SECTION "),
    (re.compile(r"\bTITRE\s{2,}"), "TITRE "),
    (re.compile(r"\bLIVRE\s{2,}"), "LIVRE "),
]

# Noise patterns
PAGE_MARKER_RE = re.compile(r"^\s*-{1,2}\s*\d{1,4}\s*-{1,2}\s*$")
PICTURE_OMITTED_RE = re.compile(
    r"^\s*\*{0,2}\s*==>\s*picture.*?intentionally omitted.*?<==\s*\*{0,2}\s*$",
    re.IGNORECASE,
)
PICTURE_TEXT_WRAPPER_RE = re.compile(
    r"^\s*\*{0,2}-{3,}\s*(Start|End) of picture text\s*-{3,}\*{0,2}\s*$", re.IGNORECASE
)
STRAY_FOOTER_ID_RE = re.compile(r"^\s*\d{8,}\s*$")


def normalize_text(text: str) -> str:
    """Normalize text by fixing common OCR artifacts."""
    for d in _DASH_CHARS:
        text = text.replace(d, "-")
    for pattern, repl in _OCR_FIXES:
        text = pattern.sub(repl, text)
    return text


def strip_ocr_noise(text: str) -> str:
    """Remove OCR artifacts like page numbers and picture placeholders."""
    out_lines = []
    for line in text.split("\n"):
        if PAGE_MARKER_RE.match(line):
            continue
        if PICTURE_OMITTED_RE.match(line):
            continue
        if PICTURE_TEXT_WRAPPER_RE.match(line):
            continue
        if STRAY_FOOTER_ID_RE.match(line):
            continue
        out_lines.append(line)
    cleaned = "\n".join(out_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned