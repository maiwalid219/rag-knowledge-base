import logging
from pathlib import Path
from typing import Dict, Any, Union

from app.services.document_service import extract_text, ExtractedDocument, DocumentPage
from app.services.ingestion_service import ingest_extracted_document
from app.services.text_cleaning_service import clean_extracted_text

logger = logging.getLogger(__name__)


def process_and_clean_pdf(file_input: Union[str, Path, bytes], filename: str = "document.pdf") -> ExtractedDocument:
    """
    Reads a PDF, extracts page-by-page text, and cleans each page's content 
    while preserving page metadata.
    """
    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found at path: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Invalid file extension for PDF processing: {path.suffix}")
        
        file_bytes = path.read_bytes()
        filename = path.name
    elif isinstance(file_input, bytes):
        file_bytes = file_input
    else:
        raise TypeError(f"Unsupported file_input type: {type(file_input).__name__}")

    # Extract pages structured via document_service
    doc: ExtractedDocument = extract_text(file_bytes=file_bytes, filename=filename)

    # Clean text per page to retain precise layout boundaries and metadata
    cleaned_pages = []
    for page in doc.pages:
        cleaned_content = clean_extracted_text(page.content)
        if cleaned_content.strip():
            cleaned_pages.append(DocumentPage(content=cleaned_content, page_number=page.page_number))

    return ExtractedDocument(
        filename=doc.filename,
        extension=doc.extension,
        pages=cleaned_pages
    )


def ingest_pdf(
    file_input: Union[str, Path, bytes],
    filename: str = "document.pdf",
    extra_metadata: Union[Dict[str, Any], None] = None
) -> Dict[str, Any]:
    """
    Loads, cleans, and ingests a PDF file with page metadata tracking into the vector store.
    """
    try:
        extracted_doc = process_and_clean_pdf(file_input=file_input, filename=filename)
        
        if not extracted_doc.pages:
            logger.warning(f"No extractable text found in PDF: {filename}")
            return {"filename": filename, "status": "empty", "number_of_chunks": 0}

        return ingest_extracted_document(doc=extracted_doc, extra_metadata=extra_metadata)

    except Exception as e:
        logger.error(f"Failed to process and ingest PDF '{filename}': {e}", exc_info=True)
        raise RuntimeError(f"PDF ingestion failed: {e}") from e


if __name__ == "__main__":
    try:
        result = ingest_pdf("example.pdf")
        print("Ingestion result:")
        print(result)
    except Exception as err:
        print(f"Error executing ingestion: {err}")