import argparse
import joblib
import numpy as np
import pandas as pd

from src.preprocessing import preprocess_corpus
from src.features import build_tfidf_features
from src.models import build_logistic_regression_model


def set_seed(seed: int = 42):
    np.random.seed(seed)


def load_data(path: str):
    df = pd.read_csv(path)

    # Column mapping for Kaggle Amazon dataset
    texts = df["review"].tolist()
    labels = df["label"].tolist()

    return texts, labels



def train(args):
    set_seed(args.seed)

    texts, labels = load_data(args.data_path)
    cleaned_texts = preprocess_corpus(texts)

    features, vectorizer = build_tfidf_features(cleaned_texts)

    model = build_logistic_regression_model(random_state=args.seed)
    model.fit(features, labels)

    joblib.dump(model, args.model_path)
    joblib.dump(vectorizer, args.vectorizer_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sentiment classifier")

    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--model-path", type=str, default="models/logreg.joblib")
    parser.add_argument("--vectorizer-path", type=str, default="models/tfidf.joblib")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    train(args)
