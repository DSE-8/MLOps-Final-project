"""
REST API of the classifier built with FastAPI.

Endpoints:
    GET  /           home page with a link to the interactive documentation
    GET  /health     health check (Docker HEALTHCHECK, CI smoke test, Render)
    POST /predict    predict row
    POST /predict/batch    predict batch
"""

from contextlib import asynccontextmanager
from pathlib import Path
import json
import time

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from mylib.classifier import ONNXClassifier
from api import metrics

BASE_DIR = Path(__file__).resolve().parent.parent
EXPORTED_MODEL_DIR = BASE_DIR / "exported_model"
MODEL_PATH = EXPORTED_MODEL_DIR / "model.onnx"
LABELS_PATH = EXPORTED_MODEL_DIR / "labels.json"
METADATA_PATH = EXPORTED_MODEL_DIR / "metadata.json"

TEMPLATES_DIR = BASE_DIR / "templates"
templates = Jinja2Templates(directory=TEMPLATES_DIR)


class PatientRecord(BaseModel):
    """Raw patient attributes matching the Stroke dataset schema."""

    gender: str = Field(..., examples=["Male"])
    age: float = Field(..., ge=0, examples=[67.0])
    hypertension: int = Field(..., ge=0, le=1, examples=[0])
    heart_disease: int = Field(..., ge=0, le=1, examples=[1])
    ever_married: str = Field(..., examples=["Yes"])
    work_type: str = Field(..., examples=["Private"])
    Residence_type: str = Field(..., examples=["Urban"])
    avg_glucose_level: float = Field(..., gt=0, examples=[228.69])
    bmi: float | None = Field(default=None, examples=[36.6])
    smoking_status: str = Field(..., examples=["formerly smoked"])


class PredictRequest(BaseModel):
    """Request payload for a single patient record."""

    features: PatientRecord


class BatchPredictRequest(BaseModel):
    """Request payload for multiple patient records."""

    instances: list[PatientRecord] = Field(
        ...,
        min_length=1,
        description="List of patient records for batch scoring.",
    )


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """
    Lifespan manager: creates classifier before yield.
    """
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise RuntimeError(
            f"Model artifacts missing! Ensure '{MODEL_PATH}' and '{LABELS_PATH}' exist."
        )

    threshold = 0.5
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
            threshold = float(metadata.get("threshold", 0.5))

    # Creates the classifier and stores it in app.state;
    app_instance.state.classifier = ONNXClassifier(
        model_path=str(MODEL_PATH),
        labels_path=str(LABELS_PATH),
        threshold=threshold,
        num_threads=2,
    )

    yield

    # Clean up
    app_instance.state.classifier = None


# Create FastAPI application instance with lifespan handler
app = FastAPI(
    title="API of the Classifier using FastAPI",
    description="API to tabular data using XGBoost and ONNX Runtime",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Home page with a link to the interactive documentation (/docs)."""
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
def health(request: Request):
    """Health check: verifies the API is running and model is loaded."""
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {
        "status": "ok",
        "num_features": len(classifier.expected_features),
        "features": sorted(classifier.expected_features),
    }


@app.get("/metrics")
def metrics_page():
    """Show the monitoring numbers for Prometheus."""
    return metrics.get_metrics()


@app.post("/predict")
async def predict_row(request: Request, payload: PredictRequest):
    """Single-row prediction endpoint."""
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    metrics.request_count.inc()
    start = time.time()
    try:
        prediction = await run_in_threadpool(
            classifier.predict, payload.features.model_dump()
        )
    except ValueError as exc:
        metrics.error_count.inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    metrics.prediction_time.observe(time.time() - start)
    metrics.record_prediction(prediction)
    return {"prediction": prediction}


@app.post("/predict/batch")
async def predict_batch(request: Request, payload: BatchPredictRequest):
    """Batch prediction endpoint for scoring multiple rows in one call."""
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    try:
        records = [item.model_dump() for item in payload.instances]
        predictions = await run_in_threadpool(classifier.predict_batch, records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {"predictions": predictions}


# Entry point (for direct execution only: python -m api.api)
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
