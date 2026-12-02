import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)

CAT_FEATURES = ["workclass", "education", "sex"]


@pytest.fixture
def sample_data():
    """
    Small census-like dataset so the tests run fast and don't depend on
    data/census.csv being present.
    """
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "age": rng.integers(18, 70, n),
        "hours-per-week": rng.integers(10, 60, n),
        "workclass": rng.choice(["Private", "State-gov", "Self-emp"], n),
        "education": rng.choice(["Bachelors", "HS-grad", "Masters"], n),
        "sex": rng.choice(["Male", "Female"], n),
        "salary": rng.choice(["<=50K", ">50K"], n),
    })


@pytest.fixture
def processed_data(sample_data):
    """Split and process the sample data the same way train_model.py does."""
    train, test = train_test_split(
        sample_data, test_size=0.20, random_state=42
    )
    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )
    return X_train, y_train, X_test, y_test


def test_train_model_uses_random_forest(processed_data):
    """
    train_model should return a fitted RandomForestClassifier.
    """
    X_train, y_train, _, _ = processed_data
    model = train_model(X_train, y_train)
    assert isinstance(model, RandomForestClassifier)
    # A fitted sklearn model has the estimators_ attribute.
    assert hasattr(model, "estimators_")


def test_inference_returns_expected_type_and_shape(processed_data):
    """
    inference should return a numpy array with one binary prediction per
    row of the input.
    """
    X_train, y_train, X_test, _ = processed_data
    model = train_model(X_train, y_train)
    preds = inference(model, X_test)
    assert isinstance(preds, np.ndarray)
    assert preds.shape[0] == X_test.shape[0]
    assert set(np.unique(preds)).issubset({0, 1})


def test_compute_model_metrics_expected_values():
    """
    compute_model_metrics should return the correct precision, recall and
    F1 for a known set of labels and predictions.
    """
    y = np.array([1, 1, 0, 0, 1])
    preds = np.array([1, 0, 0, 1, 1])
    # TP = 2, FP = 1, FN = 1
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(2 / 3)
    assert fbeta == pytest.approx(2 / 3)

    # Perfect predictions should score 1.0 on every metric.
    assert compute_model_metrics(y, y) == (1.0, 1.0, 1.0)


def test_process_data_train_test_sizes(sample_data, processed_data):
    """
    The train and test sets should have the expected sizes (80/20 split),
    the same number of feature columns, and numpy array types.
    """
    X_train, y_train, X_test, y_test = processed_data
    n = len(sample_data)
    assert X_train.shape[0] == int(n * 0.8)
    assert X_test.shape[0] == n - int(n * 0.8)
    assert X_train.shape[1] == X_test.shape[1]
    assert len(y_train) == X_train.shape[0]
    assert len(y_test) == X_test.shape[0]
    assert isinstance(X_train, np.ndarray)
    assert isinstance(y_train, np.ndarray)


def test_save_and_load_model(processed_data, tmp_path):
    """
    A model saved with save_model and read back with load_model should make
    the same predictions as the original.
    """
    X_train, y_train, X_test, _ = processed_data
    model = train_model(X_train, y_train)
    path = tmp_path / "model.pkl"
    save_model(model, str(path))
    loaded = load_model(str(path))
    assert isinstance(loaded, RandomForestClassifier)
    np.testing.assert_array_equal(
        inference(model, X_test), inference(loaded, X_test)
    )
