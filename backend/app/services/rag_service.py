import logging
from typing import Dict, Any, List, Generator, Optional
from app.services.retrieval_service import search_documents
from app.services.llm_service import generate_answer, generate_answer_stream, format_rag_prompt

logger = logging.getLogger(__name__)

EMPTY_CONTEXT_FALLBACK = "I don't know based on the provided document."


def answer_question(
    question: str,
    n_results: int = 3,
    filter_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Executes a complete RAG pipeline: retrieves documents, formats context, 
    and generates a grounded answer with rich citation metadata.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # 1. Retrieve relevant documents safely
    try:
        results = search_documents(query=question, n_results=n_results, filter_metadata=filter_metadata)
    except Exception as e:
        logger.error(f"Error during retrieval stage: {e}")
        raise RuntimeError(f"Retrieval failed: {e}") from e

    # Handle Chroma/Vector DB payloads gracefully
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    if results and "documents" in results and results["documents"]:
        documents = results["documents"][0] if isinstance(results["documents"][0], list) else results["documents"]
        if "metadatas" in results and results["metadatas"]:
            metadatas = results["metadatas"][0] if isinstance(results["metadatas"][0], list) else results["metadatas"]

    # Short-circuit if no relevant contexts are found
    if not documents:
        logger.warning(f"No context retrieved for query: '{question}'")
        return {
            "question": question,
            "answer": EMPTY_CONTEXT_FALLBACK,
            "sources": [],
        }

    # 2. Build structured prompt via centralized llm_service
    prompt = format_rag_prompt(question=question, context_chunks=documents)

    # 3. Generate answer using LLM service
    try:
        answer = generate_answer(prompt)
    except Exception as e:
        logger.error(f"Error during generation stage: {e}")
        raise RuntimeError(f"LLM Generation failed: {e}") from e

    # Build structured sources output containing chunk text & metadata
    sources = [
        {
            "content": doc,
            "metadata": metadatas[idx] if idx < len(metadatas) else {},
        }
        for idx, doc in enumerate(documents)
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }


def answer_question_stream(
    question: str,
    n_results: int = 3,
    filter_metadata: Optional[Dict[str, Any]] = None,
) -> Generator[str, None, None]:
    """
    Streams the LLM response tokens chunk-by-chunk for web UI rendering.
    """
    results = search_documents(query=question, n_results=n_results, filter_metadata=filter_metadata)
    
    documents: List[str] = []
    if results and "documents" in results and results["documents"]:
        documents = results["documents"][0] if isinstance(results["documents"][0], list) else results["documents"]

    if not documents:
        yield EMPTY_CONTEXT_FALLBACK
        return

    prompt = format_rag_prompt(question=question, context_chunks=documents)
    
    for token in generate_answer_stream(prompt):
        yield token


if __name__ == "__main__":
    query = "What does an AI engineer do?"
    
    try:
        res = answer_question(query)
        print("Question:\n", res["question"])
        print("\nAnswer:\n", res["answer"])
        print("\nSources retrieved:", len(res["sources"]))
        for i, source in enumerate(res["sources"], start=1):
            meta = source["metadata"]
            src_name = meta.get("source", "Unknown")
            page_num = meta.get("page_number", "N/A")
            print(f"--- Source {i} [{src_name} - Page {page_num}] ---")
            print(source["content"][:150] + "...\n")
    except Exception as err:
        print(f"RAG Execution failed: {err}")