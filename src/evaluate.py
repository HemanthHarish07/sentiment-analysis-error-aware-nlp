import argparse
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix
from src.preprocessing import preprocess_corpus


def load_data(path: str):
    df = pd.read_csv(path)

    texts = df["review_text"].tolist()
    labels = df["class_index"].map({1: 0, 2: 1}).tolist()

    return df, texts, labels



def evaluate(args):
    df, texts, true_labels = load_data(args.data_path)

    model = joblib.load(args.model_path)
    vectorizer = joblib.load(args.vectorizer_path)

    cleaned_texts = preprocess_corpus(texts)
    features = vectorizer.transform(cleaned_texts)

    predictions = model.predict(features)

    report = classification_report(true_labels, predictions, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(args.metrics_path)

    cm = confusion_matrix(true_labels, predictions)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(args.confusion_matrix_path)
    plt.close()

    errors = df[true_labels != predictions].copy()
    errors["predicted"] = predictions[true_labels != predictions]
    errors.to_csv(args.error_cases_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate sentiment classifier")

    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--vectorizer-path", type=str, required=True)

    parser.add_argument("--metrics-path", type=str, default="results/metrics/report.csv")
    parser.add_argument(
        "--confusion-matrix-path",
        type=str,
        default="results/confusion_matrices/confusion_matrix.png",
    )
    parser.add_argument(
        "--error-cases-path",
        type=str,
        default="results/error_cases.csv",
    )

    args = parser.parse_args()
    evaluate(args)
