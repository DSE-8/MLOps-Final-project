"""
Gradio GUI of the Classifier (frontend).

It is a microservice of its own: it does not import the logic of the project, it
only calls the /predict endpoint of the REST API (backend) through HTTP. The URL
of the API is read from the API_URL environment variable, so it does not need to
be hard-coded. It is hosted on Render as a web service of its own (see README.md).
"""

import os

import gradio as gr
import requests

# URL of the API created with FastAPI (environment variable of the GUI service)
API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

# Render's free services sleep after ~15 min of inactivity and need up to a minute to
# wake up; the first request may have to wake up the API too, so the timeout is generous
TIMEOUT = float(os.environ.get("API_TIMEOUT", "90"))


def parse_features(raw_text: str) -> list[float]:
    """Parse a comma-separated (or whitespace-separated) string into floats."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Please enter comma-separated numerical feature values.")

    # Normalize brackets/newlines so users can paste Python lists or CSV rows directly
    cleaned = raw_text.strip().strip("[]")
    tokens = [tok.strip() for tok in cleaned.split(",") if tok.strip()]

    try:
        return [float(tok) for tok in tokens]
    except ValueError as exc:
        raise ValueError(
            "All feature values must be valid numbers separated by commas."
        ) from exc


def format_prediction(prediction: dict) -> str:
    """Format the JSON prediction dictionary into a clean, readable summary."""
    label = prediction.get("class_label", "Unknown")
    class_idx = prediction.get("class_index", "?")
    pos_prob = prediction.get("positive_probability", 0.0)
    confidence = prediction.get("confidence_score", 0.0)

    return (
        f"Predicted Class: {label} (index: {class_idx})\n"
        f"Positive Class Probability: {pos_prob:.4f}\n"
        f"Confidence Score: {confidence:.4f}"
    )


def predict(features_text: str) -> str:
    """Parse user features, call the /predict API, and return a readable result."""
    try:
        features = parse_features(features_text)
    except ValueError as exc:
        return f"Input Error: {exc}"

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"features": features},
            timeout=TIMEOUT,
        )
    except requests.exceptions.Timeout:
        return "Error: the API did not answer in time (it may be starting, try again)"
    except requests.exceptions.RequestException as exc:
        return f"Error: could not connect to the API ({exc})"

    if response.ok:
        return format_prediction(response.json()["prediction"])

    try:
        detail = response.json().get("detail", response.text)
    except ValueError:  # the error body is not JSON
        detail = response.text
    return f"Error {response.status_code}: {detail}"


SAMPLE_ROW = ", ".join(["0.10"] * 20)

# GUI created using Gradio
demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        label="Feature Vector (comma-separated numbers)",
        placeholder="e.g. 0.12, -1.45, 0.88, ...",
        value=SAMPLE_ROW,
        lines=3,
    ),
    outputs=gr.Textbox(label="Prediction", lines=4),
    examples=[[SAMPLE_ROW]],
    title="Tabular Classifier created with FastAPI and Gradio",
    description=(
        "Interactive imbalanced binary classifier using the /predict endpoint of the API. "
        "Paste a comma-separated row of numerical features (with or without square brackets). "
        "The first request may take a while if the API is starting."
    ),
)

# Launch the GUI: listening on all the interfaces (0.0.0.0) and on the port given by
# the hosting platform in the PORT variable (7860, Gradio's default, locally)
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
