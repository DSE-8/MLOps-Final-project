"""
Integration testing with the API
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from api.api import app

BASE_DIR = Path(__file__).resolve().parent.parent
EXPORTED_DIR = BASE_DIR / "exported_model"
MODEL_PATH = EXPORTED_DIR / "model.onnx"
LABELS_PATH = EXPORTED_DIR / "labels.json"


@pytest.fixture(name="client")
def fixture_client():
    """Testing client from FastAPI with lifespan context execution."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(name="sample_features")
def fixture_sample_features(client: TestClient) -> list[float]:
    """Build a valid feature list matching the model's expected feature count."""
    num_features = client.get("/health").json()["num_features"]
    return [0.1] * num_features


def test_home_endpoint(client: TestClient) -> None:
    """Verify that the endpoint / returns the home page."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Classifier" in response.text


def test_health_endpoint(client: TestClient) -> None:
    """Verify that the health check answers and reports feature count."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert isinstance(payload["num_features"], int)
    assert payload["num_features"] > 0


def test_predict(client: TestClient, sample_features: list[float]) -> None:
    """Verify that /predict returns class index, label, probability, and confidence."""
    response = client.post("/predict", json={"features": sample_features})

    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    prediction = data["prediction"]
    assert prediction["class_index"] in (0, 1)
    assert isinstance(prediction["class_label"], str)
    assert 0.0 <= prediction["positive_probability"] <= 1.0
    assert 0.0 <= prediction["confidence_score"] <= 1.0


def test_predict_batch(client: TestClient, sample_features: list[float]) -> None:
    """Verify that /predict/batch scores multiple rows in a single call."""
    response = client.post(
        "/predict/batch",
        json={"instances": [sample_features, sample_features]},
    )

    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 2
    for item in data["predictions"]:
        assert item["class_index"] in (0, 1)
        assert isinstance(item["class_label"], str)


def test_invalid_parameters(client: TestClient, sample_features: list[float]) -> None:
    """Verify non-numeric values or wrong feature counts return HTTP 422."""
    bad_type = client.post("/predict", json={"features": ["not_a_number"]})
    assert bad_type.status_code == 422
    assert "detail" in bad_type.json()

    wrong_length = client.post("/predict", json={"features": sample_features[:-1]})
    assert wrong_length.status_code == 422
    assert "detail" in wrong_length.json()


def test_missing_parameters(client: TestClient) -> None:
    """Verify that missing JSON body is rejected with HTTP 422."""
    response = client.post("/predict")
    assert response.status_code == 422
    assert "detail" in response.json()


def test_model_artifacts_exist() -> None:
    """Verify serialized .onnx model and labels .json files exist on disk."""
    assert MODEL_PATH.exists(), f"Missing ONNX model file at {MODEL_PATH}"
    assert LABELS_PATH.exists(), f"Missing labels JSON file at {LABELS_PATH}"
    assert MODEL_PATH.stat().st_size > 0, "ONNX model file is empty"
