from src.preprocessing import clean_text, preprocess_corpus


def test_clean_text_basic():
    text = "This product is NOT good!!!"
    cleaned = clean_text(text)
    assert "not" in cleaned
    assert "!" not in cleaned


def test_clean_text_non_string():
    cleaned = clean_text(None)
    assert cleaned == ""


def test_preprocess_corpus_length():
    texts = ["Good product", "Bad experience"]
    processed = preprocess_corpus(texts)
    assert len(processed) == len(texts)
