from typing import Tuple
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_features(
    texts,
    max_features: int = 5000,
    ngram_range: Tuple[int, int] = (1, 2),
):
    """
    Fit a TF-IDF vectorizer and transform input texts.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        lowercase=False,
    )

    features = vectorizer.fit_transform(texts)
    return features, vectorizer
