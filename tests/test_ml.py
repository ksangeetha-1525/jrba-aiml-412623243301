import numpy as np
import pytest
import ml_utils


# --- 1. Tests for encode_labels ---

def test_encode_labels_standard():
    assert ml_utils.encode_labels(["yes", "no", "yes"]) == [1, 0, 1]


def test_encode_labels_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "  No  "]) == [1, 0, 1, 0]


def test_encode_labels_invalid_raises():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["yes", "maybe"])


# --- 2. Tests for split_and_scale ---

def test_split_and_scale_no_leakage():
    rng = np.random.default_rng(42)
    X = rng.normal(loc=50.0, scale=10.0, size=(40, 3))
    y = np.array([0] * 20 + [1] * 20)

    X_train_s, X_test_s, y_train, y_test, scaler = ml_utils.split_and_scale(
        X, y, test_size=0.25, seed=42
    )

    assert np.allclose(X_train_s.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(X_train_s.std(axis=0), 1.0, atol=1e-7)
    assert len(y_train) == 30
    assert len(y_test) == 10


# --- 3. Tests for apply_threshold ---

def test_apply_threshold_default_and_boundary():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.8]) == [0, 1, 1]


def test_apply_threshold_custom():
    assert ml_utils.apply_threshold([0.3, 0.6, 0.9], threshold=0.6) == [0, 1, 1]


# --- 4. Tests for confusion_counts ---

def test_confusion_counts_exact():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


# --- 5. Tests for precision_recall ---

def test_precision_recall_standard():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)


def test_precision_recall_zero_division():
    assert ml_utils.precision_recall([1, 1, 0, 0], [0, 0, 0, 0]) == (0.0, 0.0)


# --- 6. Tests for f1 ---

def test_f1_harmonic_mean():
    assert ml_utils.f1(0.8, 0.6) == 0.686


def test_f1_zero():
    assert ml_utils.f1(0.0, 0.0) == 0.0


# --- 7. End-to-end helper check with tmp_path ---

def test_metrics_file_roundtrip(tmp_path):
    y_true = [1, 0, 1, 0]
    y_pred = ml_utils.apply_threshold([0.9, 0.1, 0.5, 0.4], threshold=0.5)
    p, r = ml_utils.precision_recall(y_true, y_pred)
    score = ml_utils.f1(p, r)

    out_file = tmp_path / "metrics.txt"
    out_file.write_text(f"f1={score}", encoding="utf-8")
    assert out_file.read_text(encoding="utf-8") == "f1=1.0"