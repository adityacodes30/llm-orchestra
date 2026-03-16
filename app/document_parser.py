"""Document ingestion for providing context to discussions.

Supports PDF, DOCX, TXT, HTML, and common text formats.
Extracts plain text content that can be fed to the models.
"""

from __future__ import annotations

import io
from pathlib import Path

from app.models.schemas import DocumentUpload


def parse_document(filename: str, content: bytes) -> DocumentUpload:
    """Parse a document and extract text content."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return _parse_pdf(filename, content)
    elif ext == ".docx":
        return _parse_docx(filename, content)
    elif ext in (".txt", ".md", ".csv", ".html", ".htm"):
        return _parse_text(filename, content)
    else:
        return DocumentUpload(
            filename=filename,
            content_type=f"application/{ext.strip('.')}",
            text_content=content.decode("utf-8", errors="replace"),
            char_count=len(content),
        )


def _parse_pdf(filename: str, content: bytes) -> DocumentUpload:
    """Extract text from PDF using PyPDF2."""
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(content))
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)

        full_text = "\n\n".join(text_parts)
        return DocumentUpload(
            filename=filename,
            content_type="application/pdf",
            text_content=full_text,
            page_count=len(reader.pages),
            char_count=len(full_text),
        )
    except ImportError:
        return DocumentUpload(
            filename=filename,
            content_type="application/pdf",
            text_content="[PDF parsing requires PyPDF2]",
            char_count=0,
        )


def _parse_docx(filename: str, content: bytes) -> DocumentUpload:
    """Extract text from DOCX using python-docx."""
    try:
        from docx import Document

        doc = Document(io.BytesIO(content))
        text_parts = [para.text for para in doc.paragraphs if para.text.strip()]
        full_text = "\n\n".join(text_parts)
        return DocumentUpload(
            filename=filename,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            text_content=full_text,
            char_count=len(full_text),
        )
    except ImportError:
        return DocumentUpload(
            filename=filename,
            content_type="application/docx",
            text_content="[DOCX parsing requires python-docx]",
            char_count=0,
        )


def _parse_text(filename: str, content: bytes) -> DocumentUpload:
    """Parse plain text files."""
    text = content.decode("utf-8", errors="replace")
    ext = Path(filename).suffix.lower()
    content_type_map = {
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".csv": "text/csv",
        ".html": "text/html",
        ".htm": "text/html",
    }
    return DocumentUpload(
        filename=filename,
        content_type=content_type_map.get(ext, "text/plain"),
        text_content=text,
        char_count=len(text),
    )
