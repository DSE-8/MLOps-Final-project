"""
Metrics for the API.

We use the prometheus_client library to keep a few numbers about the API:
how many predictions we make, what the model says, and how long it takes.
These numbers are shown on the /metrics page, which Prometheus reads.
"""

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Response

# Number 1: how many prediction requests the API received.
request_count = Counter("api_requests_total", "Number of prediction requests.")

# Number 2: how many requests failed (errors).
error_count = Counter("api_errors_total", "Number of failed requests.")

# Number 3: how many predictions for each class ("negative" or "positive").
prediction_count = Counter(
    "model_predictions_total",
    "Number of predictions, per class.",
    ["predicted_class"],
)

# Number 4: the probabilities the model gives (so we can see their average).
prediction_probability = Histogram(
    "model_positive_probability",
    "Probability of the positive class given by the model.",
)

# Number 5: how long each prediction takes, in seconds.
prediction_time = Histogram(
    "prediction_time_seconds",
    "Time taken to make a prediction.",
)


def record_prediction(result):
    """Save the numbers from one prediction."""
    prediction_count.labels(predicted_class=result["class_label"]).inc()
    prediction_probability.observe(result["positive_probability"])


def get_metrics():
    """Return all the numbers in the format Prometheus understands."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
