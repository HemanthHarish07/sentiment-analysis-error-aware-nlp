import numpy as np

from src.models import build_logistic_regression_model
from src.features import build_tfidf_features
from src.preprocessing import preprocess_corpus


def test_logistic_regression_training_and_prediction():
    texts = [
        "this product is good",
        "this product is not good",
        "bad experience overall",
    ]
    labels = [1, 0, 0]

    cleaned = preprocess_corpus(texts)
    features, _ = build_tfidf_features(cleaned)

    model = build_logistic_regression_model(random_state=42)
    model.fit(features, labels)

    predictions = model.predict(features)

    assert len(predictions) == len(labels)
    assert isinstance(predictions[0], (int, np.integer))
