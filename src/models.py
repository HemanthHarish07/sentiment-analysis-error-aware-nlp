from sklearn.linear_model import LogisticRegression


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
