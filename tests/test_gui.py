"""
Unit testing of the Gradio GUI (gui/app.py).

The API is not called: requests.post is replaced by a mock, so these tests
check how the GUI builds the request and handles the answers and errors.
"""

from unittest.mock import MagicMock, patch

import requests
from PIL import Image

from gui import app as gui
from sample import SAMPLE_PATIENT, SAMPLE_GUI_ARGS

EXPECTED_PAYLOAD = {
    "features": {
        "gender": "Male",
        "age": 67.0,
        "hypertension": 0,
        "heart_disease": 1,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 228.69,
        "bmi": 36.6,
        "smoking_status": "formerly smoked",
    }
}


def fake_response(status_code: int, payload: dict | None):
    """Builds a fake requests.Response."""
    response = MagicMock()
    response.ok = status_code < 400
    response.status_code = status_code
    response.json.return_value = payload
    return response


def test_gui_returns_result() -> None:
    """The GUI sends the features as JSON and formats the prediction result."""
    mock_prediction = {
        "class_index": 1,
        "class_label": "positive",
        "positive_probability": 0.875,
        "confidence_score": 0.875,
    }
    with patch.object(
        gui.requests,
        "post",
        return_value=fake_response(200, {"prediction": mock_prediction}),
    ) as post:
        output = gui.predict(*SAMPLE_GUI_ARGS)

    assert "Predicted Class: positive (index: 1)" in output
    assert "Positive Class Probability: 0.8750" in output
    assert "Confidence Score: 0.8750" in output

    assert post.call_args.kwargs["json"] == {"features": SAMPLE_PATIENT}
    assert post.call_args.args[0].endswith("/predict")


def test_gui_accepts_optional_bmi() -> None:
    """Pasted Python-style lists with square brackets are parsed cleanly."""
    mock_prediction = {
        "class_index": 0,
        "class_label": "negative",
        "positive_probability": 0.12,
        "confidence_score": 0.88,
    }
    args_without_bmi = (*SAMPLE_GUI_ARGS[:8], None, SAMPLE_GUI_ARGS[9])

    with patch.object(
        gui.requests,
        "post",
        return_value=fake_response(200, {"prediction": mock_prediction}),
    ) as post:
        output = gui.predict(*args_without_bmi)

    sent_payload = post.call_args.kwargs["json"]
    assert sent_payload["features"]["bmi"] is None
    assert "Predicted Class: negative" in output


def test_gui_shows_api_error() -> None:
    """The error message of the API is shown to the user."""
    errmsg = f"Expected N features, got {len(SAMPLE_PATIENT)}"
    error = fake_response(422, {"detail": errmsg})
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(*SAMPLE_GUI_ARGS) == f"Error 422: {errmsg}"


def test_gui_shows_error_without_json() -> None:
    """If the error body is not JSON, its text is shown."""
    error = fake_response(500, None)
    error.json.side_effect = ValueError("no JSON")
    error.text = "Internal Server Error"
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(*SAMPLE_GUI_ARGS) == "Error 500: Internal Server Error"


def test_gui_handles_timeout() -> None:
    """A timeout (e.g. cold start of the backend) gives a readable message."""
    with patch.object(gui.requests, "post", side_effect=requests.exceptions.Timeout()):
        assert "did not answer in time" in gui.predict(*SAMPLE_GUI_ARGS)


def test_gui_handles_connection_error() -> None:
    """A connection error gives a readable message."""
    with patch.object(
        gui.requests, "post", side_effect=requests.exceptions.ConnectionError("down")
    ):
        assert "could not connect" in gui.predict(*SAMPLE_GUI_ARGS)


def test_gui_rejects_empty_or_invalid_input() -> None:
    missing_age = (
        "Male",
        None,
        0,
        1,
        "Yes",
        "Private",
        "Urban",
        228.69,
        36.6,
        "formerly smoked",
    )
    missing_glucose = (
        "Male",
        67.0,
        0,
        1,
        "Yes",
        "Private",
        "Urban",
        None,
        36.6,
        "formerly smoked",
    )

    with patch.object(gui.requests, "post") as post:
        assert gui.predict(*missing_age).startswith("Input Error:")
        assert gui.predict(*missing_glucose).startswith("Input Error:")
    post.assert_not_called()
