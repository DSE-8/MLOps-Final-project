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
        self.input_types: dict[str, str] = {
            inp.name: inp.type for inp in self.session.get_inputs()
        }
        self.expected_features: set[str] = set(self.input_types.keys())

        with open(labels_path, "r", encoding="utf-8") as f:
            raw_labels = json.load(f)
            self.labels = {int(k): v for k, v in raw_labels.items()}

    def preprocess(self, records: dict | list[dict]) -> dict[str, np.ndarray]:
        """Validate feature keys and convert raw record(s) into named (N, 1) arrays."""
        if isinstance(records, dict):
            batch = [records]
        elif (
            isinstance(records, list)
            and records
            and all(isinstance(r, dict) for r in records)
        ):
            batch = records
        else:
            raise ValueError(
                "Expected a feature dict or a non-empty list of feature dicts."
            )

        feed_dict: dict[str, np.ndarray] = {}
        for col, ort_type in self.input_types.items():
            missing_rows = [i for i, row in enumerate(batch) if col not in row]
            if missing_rows:
                raise ValueError(
                    f"Missing required feature '{col}' in row(s): {missing_rows}"
                )

            values = [row[col] for row in batch]
            if "string" in ort_type:
                cleaned = ["" if v is None else str(v) for v in values]
                feed_dict[col] = np.array(cleaned, dtype=object).reshape(-1, 1)
            else:
                cleaned = [np.nan if v is None else float(v) for v in values]
                feed_dict[col] = np.ascontiguousarray(
                    cleaned, dtype=np.float32
                ).reshape(-1, 1)

        return feed_dict

    def _format_prediction(self, row_probs: np.ndarray) -> dict:
        """Convert class probabilities [prob_0, prob_1] into a structured response."""
        pos_prob = float(row_probs[1])
        class_idx = int(pos_prob >= self.threshold)
        return {
            "class_index": class_idx,
            "class_label": self.labels.get(class_idx, "Unknown"),
            "positive_probability": pos_prob,
            "confidence_score": float(row_probs[class_idx]),
        }

    def predict(self, features: dict) -> dict:
        """Run single-row ONNX prediction and return label, probability, and confidence."""
        if not isinstance(features, dict):
            raise ValueError(
                "predict() expects a single feature dict. Use predict_batch() for multiple rows."
            )

        feed_dict = self.preprocess(features)
        outputs = self.session.run(None, feed_dict)
        return self._format_prediction(outputs[1][0])

    def predict_batch(self, features: list[dict]) -> list[dict]:
        """Run vectorized ONNX inference for multiple records in a single session call."""
        feed_dict = self.preprocess(features)
        outputs = self.session.run(None, feed_dict)
        return [self._format_prediction(row_probs) for row_probs in outputs[1]]
