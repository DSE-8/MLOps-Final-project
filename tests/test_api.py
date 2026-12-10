"""
Integration testing with the API
"""

from pathlib import Path
import pytest
import io
from PIL import Image
from fastapi.testclient import TestClient

from api.api import app

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_IMAGE = BASE_DIR / "img.png"
EXPORTED_DIR = BASE_DIR / "exported_model"
MODEL_PATH = EXPORTED_DIR / "model.onnx"
LABELS_PATH = EXPORTED_DIR / "labels.json"


@pytest.fixture
def client():
    """Testing client from FastAPI with lifespan context execution."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def black_64x64():
    return Image.new(mode="RGB", size=(64, 64))


def test_home_endpoint(client):
    """Verify that the endpoint / returns the home page."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Classifier" in response.text


def test_health_endpoint(client):
    """Verify that the health check answers."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client, black_64x64):
    """Verify that the endpoint /predict performs every operation correctly."""
    img_bytes = io.BytesIO()
    black_64x64.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test_pet.png", img_bytes, "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "class_label" in data["prediction"]
    assert "confidence_score" in data["prediction"]


def test_invalid_parameters(client):
    """Verify that non-numeric parameters are rejected."""
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("test.txt", b"invalid data", "text/plain")},
        )
    assert response.status_code == 400
    assert "detail" in response.json()


def test_missing_parameters(client):
    """Verify that missing parameters are rejected."""
    response = client.post(
        "/predict",
    )
    assert response.status_code == 422  # FastAPI returns 422 for validation errors
    assert "detail" in response.json()


def test_model_artifacts_exist():
    """Verify serialized .onnx model and labels .json files exist on disk."""
    assert MODEL_PATH.exists(), f"Missing ONNX model file at {MODEL_PATH}"
    assert LABELS_PATH.exists(), f"Missing labels JSON file at {LABELS_PATH}"
    assert MODEL_PATH.stat().st_size > 0, "ONNX model file is empty"
