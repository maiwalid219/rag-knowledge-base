import logging
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import List

import docx
from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class DocumentPage:
    content: str
    page_number: int


@dataclass
class ExtractedDocument:
    filename: str
    extension: str
    pages: List[DocumentPage]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.content for page in self.pages if page.content.strip())


def extract_text(file_bytes: bytes, filename: str) -> ExtractedDocument:
    """Extract structured text and page metadata from supported documents."""
    if not file_bytes:
        raise ValueError(f"File payload for '{filename}' is empty.")

    extension = Path(filename).suffix.lower().lstrip(".")

    if extension == "pdf":
        pages = extract_text_from_pdf(file_bytes)
    elif extension in ("txt", "md"):
        pages = extract_text_from_txt(file_bytes)
    elif extension == "docx":
        pages = extract_text_from_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: .{extension}")

    return ExtractedDocument(filename=filename, extension=extension, pages=pages)


def extract_text_from_pdf(file_bytes: bytes) -> List[DocumentPage]:
    """Extract text page-by-page from a PDF in memory."""
    try:
        reader = PdfReader(BytesIO(file_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(DocumentPage(content=text.strip(), page_number=idx))
        return pages
    except Exception as e:
        logger.error(f"Error reading PDF content: {e}")
        raise ValueError(f"Corrupted or unreadable PDF file: {e}") from e


def extract_text_from_txt(file_bytes: bytes) -> List[DocumentPage]:
    """Extract text safely using robust multi-encoding fallbacks."""
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    for enc in encodings:
        try:
            content = file_bytes.decode(enc).strip()
            return [DocumentPage(content=content, page_number=1)]
        except UnicodeDecodeError:
            continue
    raise ValueError("Failed to decode text file with standard encodings.")


def extract_text_from_docx(file_bytes: bytes) -> List[DocumentPage]:
    """Extract text from Word documents."""
    try:
        doc = docx.Document(BytesIO(file_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs)
        return [DocumentPage(content=full_text, page_number=1)]
    except Exception as e:
        logger.error(f"Error reading DOCX content: {e}")
        raise ValueError(f"Corrupted or unreadable DOCX file: {e}") from e