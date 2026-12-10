"""
Classifier library: the business logic shared by the CLI and the API.
"""

import json
import io
import numpy as np
from PIL import Image
import onnxruntime as ort


class ONNXPetClassifier:
    def __init__(self, model_path: str, labels_path: str, num_threads: int = 2):
        "Initialize the configuration and the labels."

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads

        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

        with open(labels_path, "r", encoding="utf-8") as f:
            self.labels = json.load(f)

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        """Resize to 224x224, scale to [0, 1], and add batch dimesion."""

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = image.resize((224, 224))
        img_array = np.array(image, dtype=np.float32) / 255.0
        img_array = np.transpose(img_array, (2, 0, 1))
        return np.expand_dims(img_array, axis=0)

    def predict(self, image_bytes: bytes) -> dict:
        """Run ONNX prediction and return class label."""

        input_tensor = self.preprocess(image_bytes)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        logits = outputs[0][0]

        class_idx = int(np.argmax(logits))
        class_label = self.labels.get(
            str(class_idx), self.labels.get(class_idx, "Unknown")
        )

        exp_logits = np.exp(logits - np.max(logits))
        probabilities = exp_logits / np.sum(exp_logits)

        return {
            "class_index": class_idx,
            "class_label": class_label,
            "confidence_score": float(np.max(probabilities)),
        }
