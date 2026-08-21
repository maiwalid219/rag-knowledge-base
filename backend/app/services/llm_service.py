import logging
from typing import AsyncGenerator, Generator, List, Dict, Optional
from ollama import chat, ChatResponse, ResponseError

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "qwen2.5vl:3b"

SYSTEM_PROMPT = """You are an accurate and concise assistant for answering questions based on retrieved document context.

Strict Rules:
1. Rely strictly on the provided Context to answer the Question.
2. If the context does not contain enough information to answer, state clearly: "I cannot answer this based on the provided documents."
3. Do not invent or assume information not present in the context.
4. Keep answers clear, structured, and factual.
"""


def format_rag_prompt(question: str, context_chunks: List[str]) -> str:
    """Combines user question and retrieved contexts into a structured prompt."""
    formatted_context = "\n---\n".join(context_chunks)
    return f"Context:\n{formatted_context}\n\nQuestion: {question}"


def generate_answer(
    prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
    model_name: str = DEFAULT_MODEL_NAME,
    temperature: float = 0.1,
    num_ctx: int = 4096,
) -> str:
    """
    Generates a complete response from Ollama synchronously with safety options.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    options = {
        "temperature": temperature,
        "num_ctx": num_ctx,
    }

    try:
        response: ChatResponse = chat(
            model=model_name,
            messages=messages,
            options=options,
        )
        return response.message.content
    except ResponseError as e:
        logger.error(f"Ollama API error ({e.status_code}): {e.error}")
        raise RuntimeError(f"LLM Generation failed: {e.error}") from e
    except Exception as e:
        logger.error(f"Unexpected error calling Ollama service: {e}")
        raise RuntimeError(f"Could not generate answer: {e}") from e


def generate_answer_stream(
    prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
    model_name: str = DEFAULT_MODEL_NAME,
    temperature: float = 0.1,
    num_ctx: int = 4096,
) -> Generator[str, None, None]:
    """
    Streams tokens chunk-by-chunk for UI integration (FastAPI EventSource / WebSockets).
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    options = {
        "temperature": temperature,
        "num_ctx": num_ctx,
    }

    try:
        stream = chat(
            model=model_name,
            messages=messages,
            options=options,
            stream=True,
        )
        for chunk in stream:
            if chunk.message and chunk.message.content:
                yield chunk.message.content
    except Exception as e:
        logger.error(f"Streaming error from Ollama: {e}")
        raise RuntimeError(f"LLM Stream failed: {e}") from e


if __name__ == "__main__":
    test_context = [
        "AI Engineers construct end-to-end applications powered by machine learning and large language models.",
        "They bridge the gap between software development and model research."
    ]
    test_query = "What does an AI Engineer do?"
    
    full_prompt = format_rag_prompt(question=test_query, context_chunks=test_context)

    print("Generating Answer...")
    answer = generate_answer(full_prompt)
    print("\nAnswer:\n", answer)