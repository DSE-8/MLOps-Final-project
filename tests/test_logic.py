"""
Unit testing of the application's logic
"""

import io
from PIL import Image, ImageChops
import pytest
import random
from pathlib import Path

from mylib.classifier import ONNXPetClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
EXPORTED_DIR = BASE_DIR / "exported_model"
MODEL_PATH = EXPORTED_DIR / "model.onnx"
LABELS_PATH = EXPORTED_DIR / "labels.json"


@pytest.fixture
def black_64x64():
    img = Image.new(mode="RGB", size=(64, 64), color="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_predict(black_64x64):
    random.seed(42)
    classifier = ONNXPetClassifier(
        model_path=str(MODEL_PATH), labels_path=str(LABELS_PATH)
    )
    result = classifier.predict(black_64x64)
    assert isinstance(result, dict)

    assert "class_index" in result
    assert "class_label" in result
    assert "confidence_score" in result

    assert isinstance(result["class_label"], str)
    assert isinstance(result["class_index"], int)
    assert isinstance(result["confidence_score"], float)
