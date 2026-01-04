import re
import string
from typing import List


def clean_text(text: str) -> str:
    """
    Perform minimal and deterministic text cleaning.
    Preserves negation and sentiment-carrying words.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    # Remove punctuation except apostrophes
    punctuation = string.punctuation.replace("'", "")
    text = text.translate(str.maketrans("", "", punctuation))

    return text.strip()


def preprocess_corpus(texts: List[str]) -> List[str]:
    """
    Apply text cleaning to a list of documents.
    """
    return [clean_text(t) for t in texts]
