from sklearn.linear_model import LogisticRegression
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout


def build_logistic_regression_model(random_state: int = 42):
    """
    Build a logistic regression classifier for sentiment analysis.
    """
    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        n_jobs=-1,
    )
    return model


def build_lstm_model(
    vocab_size: int,
    embedding_dim: int = 100,
    input_length: int = 200,
):
    """
    Build an LSTM-based sentiment classification model.
    """
    model = Sequential()
    model.add(
        Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            input_length=input_length,
        )
    )
    model.add(LSTM(128, return_sequences=False))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
