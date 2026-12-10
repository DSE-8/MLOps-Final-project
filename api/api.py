"""
REST API of the classifier built with FastAPI.

Endpoints:
    GET  /           home page with a link to the interactive documentation
    GET  /health     health check (Docker HEALTHCHECK, CI smoke test, Render)
    POST /predict  prediction ##(form data: op, a, b)
"""

import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, HTTPException, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from mylib.classifier import ONNXPetClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
EXPORTED_MODEL_DIR = BASE_DIR / "exported_model"
MODEL_PATH = EXPORTED_MODEL_DIR / "model.onnx"
LABELS_PATH = EXPORTED_MODEL_DIR / "labels.json"

TEMPLATES_DIR = BASE_DIR / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """
    Lifespan manager: creates classifier before yield.
    """
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise RuntimeError(
            f"Model artifacts missing! Ensure '{MODEL_PATH}' and '{LABELS_PATH}' exist."
        )

    # Creates the classifier and stores it in app.state;
    app_instance.state.classifier = ONNXPetClassifier(
        model_path=str(MODEL_PATH),
        labels_path=str(LABELS_PATH),
        num_threads=2,
    )

    yield

    # Clean up
    app_instance.state.classifier = None


# Create FastAPI application instance with lifespan handler
app = FastAPI(
    title="API of the Classifier using FastAPI",
    description="API to classify Oxford-IIIT Pet images using ONNX Runtime",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Home page with a link to the interactive documentation (/docs)."""
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
def health():
    """Health check: it answers while the API is running."""
    return {"status": "ok"}


@app.post("/predict")
async def predict_image(request: Request, file: UploadFile = File(...)):
    """
    Prediction endpoint.
    """
    try:
        contents = await file.read()
        Image.open(io.BytesIO(contents)).verify()
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc

    classifier = request.app.state.classifier
    if classifier is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    # Prediction
    prediction = await run_in_threadpool(classifier.predict, contents)
    return {"prediction": prediction}


# Entry point (for direct execution only: python -m api.api)
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
