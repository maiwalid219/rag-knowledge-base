import logging
from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.services.rag_service import answer_question, answer_question_stream

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/rag",
    tags=["RAG"]
)


class QuestionRequest(BaseModel):
    question: str = Field(
        ..., 
        min_length=1, 
        max_length=2000, 
        description="User query string",
        examples=["What does an AI engineer do?"]
    )
    n_results: Optional[int] = Field(
        default=3, 
        ge=1, 
        le=10, 
        description="Number of context chunks to retrieve"
    )
    filter_metadata: Optional[Dict[str, Any]] = Field(
        default=None, 
        description="Optional ChromaDB metadata filter dict",
        examples=[{"source": "example.pdf"}]
    )


@router.post("/ask", status_code=status.HTTP_200_OK)
async def ask_question(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be whitespace or empty."
        )

    try:
        result = await run_in_threadpool(
            answer_question,
            question=request.question,
            n_results=request.n_results,
            filter_metadata=request.filter_metadata
        )
        return result

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Error in /rag/ask: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate answer: {str(e)}"
        )


@router.post("/stream")
async def ask_question_stream(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be whitespace or empty."
        )

    try:
        def stream_generator():
            for token in answer_question_stream(
                question=request.question,
                n_results=request.n_results,
                filter_metadata=request.filter_metadata
            ):
                yield token

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream"
        )

    except Exception as e:
        logger.error(f"Error in /rag/stream: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to stream response: {str(e)}"
        )