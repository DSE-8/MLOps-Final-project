"""
Unit testing of the Gradio GUI (gui/app.py).

The API is not called: requests.post is replaced by a mock, so these tests
check how the GUI builds the request and handles the answers and errors.
"""

from unittest.mock import MagicMock, patch

import requests
from PIL import Image

from gui import app as gui

SAMPLE_INPUT = "0.1, -0.5, 1.25"
EXPECTED_FEATURES = [0.1, -0.5, 1.25]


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
        output = gui.predict(SAMPLE_INPUT)

    assert "Predicted Class: positive (index: 1)" in output
    assert "Positive Class Probability: 0.8750" in output
    assert "Confidence Score: 0.8750" in output

    assert post.call_args.kwargs["json"] == {"features": EXPECTED_FEATURES}
    assert post.call_args.args[0].endswith("/predict")


def test_gui_accepts_bracketed_input() -> None:
    """Pasted Python-style lists with square brackets are parsed cleanly."""
    mock_prediction = {
        "class_index": 0,
        "class_label": "negative",
        "positive_probability": 0.12,
        "confidence_score": 0.88,
    }
    with patch.object(
        gui.requests,
        "post",
        return_value=fake_response(200, {"prediction": mock_prediction}),
    ) as post:
        output = gui.predict(f"[{SAMPLE_INPUT}]")

    assert "Predicted Class: negative (index: 0)" in output
    assert post.call_args.kwargs["json"] == {"features": EXPECTED_FEATURES}


def test_gui_shows_api_error() -> None:
    """The error message of the API is shown to the user."""
    errmsg = f"Expected N features, got {len(EXPECTED_FEATURES)}"
    error = fake_response(422, {"detail": errmsg})
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(SAMPLE_INPUT) == f"Error 422: {errmsg}"


def test_gui_shows_error_without_json() -> None:
    """If the error body is not JSON, its text is shown."""
    error = fake_response(500, None)
    error.json.side_effect = ValueError("no JSON")
    error.text = "Internal Server Error"
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(SAMPLE_INPUT) == "Error 500: Internal Server Error"


def test_gui_handles_timeout() -> None:
    """A timeout (e.g. cold start of the backend) gives a readable message."""
    with patch.object(gui.requests, "post", side_effect=requests.exceptions.Timeout()):
        assert "did not answer in time" in gui.predict(SAMPLE_INPUT)


def test_gui_handles_connection_error() -> None:
    """A connection error gives a readable message."""
    with patch.object(
        gui.requests, "post", side_effect=requests.exceptions.ConnectionError("down")
    ):
        assert "could not connect" in gui.predict(SAMPLE_INPUT)


def test_gui_rejects_empty_or_invalid_input() -> None:
    """The API is not called if the feature string is empty or non-numeric."""
    with patch.object(gui.requests, "post") as post:
        assert gui.predict("").startswith("Input Error:")
        assert gui.predict("   ").startswith("Input Error:")
        assert gui.predict("0.1, not_a_number, 0.3").startswith("Input Error:")
    post.assert_not_called()
