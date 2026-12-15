"""
Classifier selection library.
"""

import json
import os
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient
import onnxruntime as ort

MODEL_NAME = "oxford_pets_classifier"
OUTPUT_DIR = "./exported_model"


def main():
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Query registered versions
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    best_version = None
    best_val_acc = -1.0

    for ver in versions:
        run = client.get_run(ver.run_id)
        val_acc = run.data.metrics.get("val_acc", 0.0)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_version = ver

    print(f"Selected Version {best_version.version} (Val Acc: {best_val_acc:.4f})")

    # Load model and set eval mode
    model_uri = f"runs:/{best_version.run_id}/model"
    model = mlflow.pytorch.load_model(model_uri)
    model.to("cpu")
    model.eval()

    # Evaluate once on test
    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor()]
    )
    test_dataset = datasets.OxfordIIITPet(
        root="./data", split="test", download=True, transform=transform
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

    test_accuracy = correct / total
    print(f"Test Accuracy: {test_accuracy:.4f}")

    client.log_metric(best_version.run_id, "test_accuracy", test_accuracy)

    # Export model to single ONNX file (opset 18)
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        external_data=False,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2

    # Verify output between PyTorch and ONNX Runtime
    ort_session = ort.InferenceSession(
        onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
    )
    ort_outputs = ort_session.run(None, {"input": dummy_input.numpy()})

    with torch.no_grad():
        pt_outputs = model(dummy_input).numpy()

    np.testing.assert_allclose(pt_outputs, ort_outputs[0], rtol=1e-03, atol=1e-05)
    print("ONNX verification successful!")

    mlflow.artifacts.download_artifacts(
        run_id=best_version.run_id, artifact_path="labels.json", dst_path=OUTPUT_DIR
    )

    client.set_registered_model_alias(MODEL_NAME, "champion", best_version.version)

    # Save metadata JSON next to ONNX model
    metadata = {
        "model_name": MODEL_NAME,
        "version": best_version.version,
        "run_id": best_version.run_id,
        "val_accuracy": best_val_acc,
        "test_accuracy": test_accuracy,
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)


if __name__ == "__main__":
    main()
