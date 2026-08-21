from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.services.document_service import extract_text, ExtractedDocument, DocumentPage
from app.services.ingestion_service import ingest_extracted_document
from app.services.text_cleaning_service import clean_extracted_text

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt", "md"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB limit


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)):
    """Uploads, extracts, cleans, and ingests a document into the vector database."""
    if not file.filename or not file.filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required."
        )

    ext = Path(file.filename).suffix.lower().lstrip(".")
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type. Allowed extensions: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    try:
        file_bytes = await file.read()

        if len(file_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty."
            )

        if len(file_bytes) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)}MB."
            )

        # 1. Extract structured pages from file bytes
        extracted_doc: ExtractedDocument = extract_text(
            file_bytes=file_bytes,
            filename=file.filename
        )

        # 2. Clean content on each page while preserving page metadata
        cleaned_pages = []
        for page in extracted_doc.pages:
            cleaned_content = clean_extracted_text(page.content)
            if cleaned_content.strip():
                cleaned_pages.append(
                    DocumentPage(content=cleaned_content, page_number=page.page_number)
                )

        if not cleaned_pages:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No readable text could be extracted from the document."
            )

        processed_doc = ExtractedDocument(
            filename=extracted_doc.filename,
            extension=extracted_doc.extension,
            pages=cleaned_pages
        )

        # 3. Ingest structured document into Chroma DB
        ingestion_result = ingest_extracted_document(doc=processed_doc)

        return {
            "filename": file.filename,
            "status": ingestion_result["status"],
            "pages_processed": ingestion_result["pages_processed"],
            "number_of_chunks": ingestion_result["number_of_chunks"]
        }

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process document: {str(e)}"
        )