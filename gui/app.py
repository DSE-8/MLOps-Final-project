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


FEATURE_KEYS = (
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
)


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


def _build_payload(values: tuple) -> dict:
    """Validate required numeric inputs and assemble the /predict JSON payload."""
    raw = dict(zip(FEATURE_KEYS, values))
    if raw["age"] is None or raw["avg_glucose_level"] is None:
        raise ValueError("Age and Average Glucose Level are required.")

    return {
        "features": {
            "gender": str(raw["gender"]),
            "age": float(raw["age"]),
            "hypertension": int(raw["hypertension"]),
            "heart_disease": int(raw["heart_disease"]),
            "ever_married": str(raw["ever_married"]),
            "work_type": str(raw["work_type"]),
            "Residence_type": str(raw["Residence_type"]),
            "avg_glucose_level": float(raw["avg_glucose_level"]),
            "bmi": None if raw["bmi"] is None else float(raw["bmi"]),
            "smoking_status": str(raw["smoking_status"]),
        }
    }


def predict(*args) -> str:
    """Build patient feature payload, call the /predict API, and return a readable result."""
    try:
        payload = _build_payload(args)
    except ValueError as exc:
        return f"Input Error: {exc}"

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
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


# GUI created using Gradio
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Dropdown(["Male", "Female", "Other"], value="Male", label="Gender"),
        gr.Number(value=67.0, minimum=0, maximum=120, label="Age"),
        gr.Radio([("No", 0), ("Yes", 1)], value=0, label="Hypertension"),
        gr.Radio([("No", 0), ("Yes", 1)], value=1, label="Heart Disease"),
        gr.Radio(["Yes", "No"], value="Yes", label="Ever Married"),
        gr.Dropdown(
            ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
            value="Private",
            label="Work Type",
        ),
        gr.Radio(["Urban", "Rural"], value="Urban", label="Residence Type"),
        gr.Number(value=228.69, minimum=0.1, label="Average Glucose Level"),
        gr.Number(value=36.6, minimum=0, label="BMI (leave empty if unknown)"),
        gr.Dropdown(
            ["formerly smoked", "never smoked", "smokes", "Unknown"],
            value="formerly smoked",
            label="Smoking Status",
        ),
    ],
    outputs=gr.Textbox(label="Prediction", lines=4),
    examples=[
        [
            "Male",
            67.0,
            0,
            1,
            "Yes",
            "Private",
            "Urban",
            228.69,
            36.6,
            "formerly smoked",
        ],
        ["Female", 28.0, 0, 0, "No", "Private", "Rural", 85.5, 22.1, "never smoked"],
    ],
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
