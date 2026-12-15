"""
Classifier library: the business logic.
"""

import json
import io
import numpy as np
from PIL import Image
import onnxruntime as ort


class ONNXTabularClassifier:
    def __init__(self, model_path: str, labels_path: str, num_threads: int = 2):
        """Initialize the configuration and the labels."""

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads

        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.num_features = self.session.get_inputs()[0].shape[1]

        with open(labels_path, "r", encoding="utf-8") as f:
            self.labels = json.load(f)

    def preprocess(self, features: list[float] | np.ndarray) -> np.ndarray:
        """Validate feature count, cast to float32, and add batch dimension."""

        arr = np.asarray(features, dtype=np.float32)

        if arr.ndim == 1:
            arr = np.expand_dims(arr, axis=0)

        if arr.shape[1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} features, got {arr.shape[1]}"
            )

        return arr

    def predict(self, features: list[float] | np.ndarray) -> dict:
        """Run ONNX prediction and return class label and confidence score."""

        input_tensor = self.preprocess(features)
        outputs = self.session.run(None, {self.input_name: input_tensor})

        # onnxmltools outputs [predicted_labels (N,), probabilities (N, 2)]
        probabilities = outputs[1][0]

        class_idx = int(np.argmax(probabilities))
        class_label = self.labels.get(
            str(class_idx), self.labels.get(class_idx, "Unknown")
        )

        return {
            "class_index": class_idx,
            "class_label": class_label,
            "confidence_score": float(np.max(probabilities)),
        }