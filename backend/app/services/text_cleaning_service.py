import logging
import re
import unicodedata

logger = logging.getLogger(__name__)


def clean_extracted_text(
    text: str,
    preserve_paragraphs: bool = True,
    normalize_unicode: bool = True
) -> str:
    """
    Cleans raw extracted document text while preserving structural paragraph breaks 
    essential for downstream chunking algorithms.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")

    if not text.strip():
        return ""

    # 1. Unicode Normalization (converts accents & special glyphs into canonical forms)
    if normalize_unicode:
        text = unicodedata.normalize("NFC", text)

    # 2. Convert common non-breaking spaces & obscure whitespace to standard space
    text = text.replace("\xa0", " ").replace("\u200b", "")

    # 3. Strip non-printable ASCII control characters (keep standard \n and \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    # 4. Clean punctuation spaces without mangling words
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)

    if preserve_paragraphs:
        # Standardize multiple consecutive newlines to double newline (paragraph boundary)
        text = re.sub(r"\r\n?", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)          # Clean horizontal spaces
        text = re.sub(r" \n", "\n", text)             # Strip trailing line spaces
        text = re.sub(r"\n{3,}", "\n\n", text)        # Normalize excessive paragraph breaks
    else:
        # Collapse all whitespace into single spaces (for legacy flat pipelines)
        text = re.sub(r"\s+", " ", text)
        # Collapses artificial newlines within words/phrases
        text = re.sub(r'(?<=\w)\n+(?=\w)', ' ', text)

    return text.strip()


if __name__ == "__main__":
    sample_text = "This is a paragraph.\xa0 \n\n  Another paragraph with   bad spaces ! \n\n\n Third section ( test )."
    cleaned = clean_extracted_text(sample_text)
    print("Cleaned Output:\n", repr(cleaned))