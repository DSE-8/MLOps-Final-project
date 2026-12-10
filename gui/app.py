"""
Gradio GUI of the Classifier (frontend).

It is a microservice of its own: it does not import the logic of the project, it
only calls the /calculate endpoint of the REST API (backend) through HTTP. The URL
of the API is read from the API_URL environment variable, so it does not need to
be hard-coded. It is hosted on Render as a web service of its own (see README.md).
"""
import io
import os

import gradio as gr
import requests

# URL of the API created with FastAPI (environment variable of the GUI service)
API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

# Render's free services sleep after ~15 min of inactivity and need up to a minute to
# wake up; the first request may have to wake up the API too, so the timeout is generous
TIMEOUT = float(os.environ.get("API_TIMEOUT", "90"))

def predict(image):
    """Calls the API and returns the predicted class or a readable error message."""
    if image is None:
        return "Error: an image is required"

    # Convert the PIL Image from Gradio into PNG bytes in memory
    img_bytes = io.BytesIO()
    image.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    files = {"file": ("image.png", img_bytes, "image/png")}

    try:
        response = requests.post(
            f"{API_URL}/predict", files=files, timeout=TIMEOUT
        )
    except requests.exceptions.Timeout:
        return "Error: the API did not answer in time (it may be starting, try again)"
    except requests.exceptions.RequestException as exc:
        return f"Error: could not connect to the API ({exc})"

    if response.ok:
        return str(response.json()["prediction"])

    try:
        detail = response.json().get("detail", response.text)
    except ValueError:  # the error body is not JSON
        detail = response.text
    return f"Error {response.status_code}: {detail}"


# GUI created using Gradio
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Image to classify"),
    outputs=gr.Textbox(label="Prediction"),
    title="Classifier created with FastAPI and Gradio",
    description=(
        "Interactive classifier using the /predict endpoint of the API. "
        "The first request may take a while if the API is starting."
    ),
)

# Launch the GUI: listening on all the interfaces (0.0.0.0) and on the port given by
# the hosting platform in the PORT variable (7860, Gradio's default, locally)
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
