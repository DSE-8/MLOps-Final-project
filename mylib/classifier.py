"""
Classifier library: the business logic.
"""

import json
import numpy as np
import onnxruntime as ort


class ONNXClassifier:
    def __init__(
        self,
        model_path: str,
        labels_path: str,
        threshold: float = 0.5,
        num_threads: int = 2,
    ):
        """Initialize the ONNX session, input schema, decision threshold, and labels."""
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be between 0 and 1, got {threshold}")

        self.threshold = threshold

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads

        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.num_features = self.session.get_inputs()[0].shape[1]

        with open(labels_path, "r", encoding="utf-8") as f:
            raw_labels = json.load(f)
            self.labels = {int(k): v for k, v in raw_labels.items()}

    def preprocess(self, features: list[float] | np.ndarray) -> np.ndarray:
        """Validate shape/feature count and cast to contiguous float32 2D array."""
        arr = np.ascontiguousarray(features, dtype=np.float32)

        if arr.ndim == 1:
            arr = np.expand_dims(arr, axis=0)
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D input array, got {arr.ndim}D")

        if arr.shape[1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} features, got {arr.shape[1]}"
            )

        return arr

    def predict(self, features: list[float] | np.ndarray) -> dict:
        """Run single-row ONNX prediction and return label, probability, and confidence."""
        input_tensor = self.preprocess(features)
        if input_tensor.shape[0] != 1:
            raise ValueError(
                f"predict() expects 1 sample, got {input_tensor.shape[0]}. Use predict_batch() for multiple rows."
            )

        outputs = self.session.run(None, {self.input_name: input_tensor})

        # With zipmap=False, outputs[1] has shape (1, 2): [prob_class_0, prob_class_1]
        probabilities = outputs[1][0]
        pos_prob = float(probabilities[1])

        class_idx = int(pos_prob >= self.threshold)
        class_label = self.labels.get(class_idx, "Unknown")

        return {
            "class_index": class_idx,
            "class_label": class_label,
            "positive_probability": pos_prob,
            "confidence_score": float(probabilities[class_idx]),
        }

    def predict_batch(self, features: list[list[float]] | np.ndarray) -> list[dict]:
        """Run vectorized ONNX inference for multiple rows in a single session call."""
        input_tensor = self.preprocess(features)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        probabilities = outputs[1]  # Shape: (N, 2)

        results = []
        for row_probs in probabilities:
            pos_prob = float(row_probs[1])
            class_idx = int(pos_prob >= self.threshold)
            results.append(
                {
                    "class_index": class_idx,
                    "class_label": self.labels.get(class_idx, "Unknown"),
                    "positive_probability": pos_prob,
                    "confidence_score": float(row_probs[class_idx]),
                }
            )
        return results
