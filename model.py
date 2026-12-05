
from sklearn.ensemble import IsolationForest


def train_model(X):
    """
    Train an unsupervised fraud anomaly detection model.
    """

    model = IsolationForest(
        n_estimators=100,
        contamination=0.002,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X)

    return model


def predict_fraud(model, X):
    """
    Predict anomalies: -1 = suspicious, 1 = normal.
    """

    predictions = model.predict(X)

    return (predictions == -1).astype(int)
