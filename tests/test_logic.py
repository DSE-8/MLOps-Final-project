"""
Unit testing of the application's logic
"""

import pytest
import numpy as np
from pathlib import Path
from sample import SAMPLE_PATIENT

from mylib.classifier import ONNXClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
EXPORTED_DIR = BASE_DIR / "exported_model"
MODEL_PATH = EXPORTED_DIR / "model.onnx"
LABELS_PATH = EXPORTED_DIR / "labels.json"


@pytest.fixture(name="classifier")
def fixture_classifier() -> ONNXClassifier:
    """Instantiate the exported ONNX tabular classifier."""
    return ONNXClassifier(model_path=str(MODEL_PATH), labels_path=str(LABELS_PATH))


def test_predict(classifier: ONNXClassifier) -> None:
    """Verify single-row prediction output schema, types, and value bounds."""
    result = classifier.predict(SAMPLE_PATIENT)
    assert isinstance(result, dict)

    assert "class_index" in result
    assert "class_label" in result
    assert "positive_probability" in result
    assert "confidence_score" in result

    assert isinstance(result["class_index"], int)
    assert result["class_index"] in (0, 1)
    assert isinstance(result["class_label"], str)
    assert isinstance(result["positive_probability"], float)
    assert isinstance(result["confidence_score"], float)
    assert 0.0 <= result["positive_probability"] <= 1.0
    assert 0.0 <= result["confidence_score"] <= 1.0


def test_predict_batch(classifier: ONNXClassifier) -> None:
    """Verify vectorized batch prediction across multiple rows."""
    batch = [SAMPLE_PATIENT, SAMPLE_PATIENT, SAMPLE_PATIENT]
    results = classifier.predict_batch(batch)

    assert isinstance(results, list)
    assert len(results) == 3
    for item in results:
        assert item["class_index"] in (0, 1)
        assert isinstance(item["class_label"], str)
        assert 0.0 <= item["positive_probability"] <= 1.0


def test_threshold_behavior() -> None:
    """Verify custom decision thresholds adjust class_index on imbalanced data."""
    low_thresh_clf = ONNXClassifier(
        model_path=str(MODEL_PATH), labels_path=str(LABELS_PATH), threshold=0.001
    )
    high_thresh_clf = ONNXClassifier(
        model_path=str(MODEL_PATH), labels_path=str(LABELS_PATH), threshold=0.999
    )

    assert low_thresh_clf.predict(SAMPLE_PATIENT)["class_index"] == 1
    assert high_thresh_clf.predict(SAMPLE_PATIENT)["class_index"] == 0


def test_invalid_inputs(classifier: ONNXClassifier) -> None:
    """Verify clear ValueErrors are raised for bad shapes or feature counts."""
    with pytest.raises(ValueError, match="single feature dict"):
        classifier.predict([])

    with pytest.raises(ValueError, match="non-empty list of feature dicts"):
        classifier.predict_batch([])

    with pytest.raises(ValueError, match="threshold"):
        ONNXClassifier(
            model_path=str(MODEL_PATH), labels_path=str(LABELS_PATH), threshold=1.5
        )
