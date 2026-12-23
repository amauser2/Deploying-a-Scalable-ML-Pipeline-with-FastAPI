import gzip
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from ml.data import process_data


def train_model(X_train, y_train):
    """Train a random forest classifier."""
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Return precision, recall and F1 for the positive class."""
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    fbeta = fbeta_score(y, preds, beta=1, zero_division=0)
    return precision, recall, fbeta


def inference(model, X):
    """Return the model's predictions."""
    return model.predict(X)


def save_model(model, path):
    """Save a model or encoder to a pickle file."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wb") as file:
        pickle.dump(model, file)


def load_model(path):
    """Load a model or encoder from a pickle file."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as file:
        return pickle.load(file)


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features, label, encoder, lb,
    model
):
    """Calculate metrics for one value of a categorical feature."""
    sliced_data = data[data[column_name] == slice_value]
    X, y, _, _ = process_data(
        sliced_data, categorical_features=categorical_features,
        label=label, training=False, encoder=encoder, lb=lb
    )
    preds = inference(model, X)
    return compute_model_metrics(y, preds)
