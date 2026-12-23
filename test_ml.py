import numpy as np
import pandas as pd
import pytest

from ml.data import process_data
from ml.model import (
    compute_model_metrics, inference, load_model,
    performance_on_categorical_slice, save_model, train_model,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "age": [20, 40, 30, 50],
        "workclass": ["Private", "Gov", "Private", "Gov"],
        "salary": ["<=50K", ">50K", ">50K", "<=50K"],
    })


def test_process_data(sample_data):
    X, y, encoder, lb = process_data(
        sample_data, categorical_features=["workclass"], label="salary"
    )
    assert X.shape == (4, 3)
    assert list(y) == [0, 1, 1, 0]
    new_data = pd.DataFrame({"age": [25], "workclass": ["Other"]})
    X_new, _, _, _ = process_data(
        new_data, categorical_features=["workclass"], training=False,
        encoder=encoder, lb=lb
    )
    assert X_new.shape == (1, 3)


def test_metrics():
    precision, recall, f1 = compute_model_metrics(
        np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    )
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)


def test_train_inference_and_save(sample_data, tmp_path):
    X, y, _, _ = process_data(
        sample_data, categorical_features=["workclass"], label="salary"
    )
    model = train_model(X, y)
    preds = inference(model, X)
    assert len(preds) == len(y)
    assert set(preds).issubset({0, 1})
    path = tmp_path / "model.pkl"
    save_model(model, path)
    loaded = load_model(path)
    assert np.array_equal(preds, inference(loaded, X))
    path = tmp_path / "model.pkl.gz"
    save_model(model, path)
    loaded = load_model(path)
    assert np.array_equal(preds, inference(loaded, X))


def test_slice_metrics(sample_data):
    X, y, encoder, lb = process_data(
        sample_data, categorical_features=["workclass"], label="salary"
    )
    model = train_model(X, y)
    result = performance_on_categorical_slice(
        sample_data, "workclass", "Private", ["workclass"],
        "salary", encoder, lb, model
    )
    subset = sample_data[sample_data["workclass"] == "Private"]
    X_slice, y_slice, _, _ = process_data(
        subset, categorical_features=["workclass"], label="salary",
        training=False, encoder=encoder, lb=lb
    )
    expected = compute_model_metrics(y_slice, inference(model, X_slice))
    assert result == pytest.approx(expected)
