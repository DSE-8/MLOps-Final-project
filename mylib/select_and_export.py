"""
Classifier selection library.
"""

import json
import os
import numpy as np
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient
import onnxruntime as ort
from onnxmltools.convert import convert_xgboost
from sklearn.metrics import average_precision_score
from onnxmltools.convert.common.data_types import FloatTensorType
import xgboost as xgb

from mylib.data import get_splits

MODEL_NAME = "XGBoost_classifier"
OUTPUT_DIR = "./exported_model"
SEED = 42


def select_best_version(client: MlflowClient):
    """Find registered model version with highest validation PR-AUC."""
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise RuntimeError(f"No registered model versions found for '{MODEL_NAME}'.")

    best_version = None
    best_val_pr_auc = -1.0

    for ver in versions:
        run = client.get_run(ver.run_id)
        val_pr_auc = run.data.metrics.get(
            "champion_val_pr_auc", run.data.metrics.get("val_pr_auc", 0.0)
        )
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_version = ver

    return best_version, best_val_pr_auc


def export_and_verify_onnx(
    model: xgb.Booster, sample_batch: np.ndarray, onnx_path: str
) -> None:
    """Convert XGBoost Booster to ONNX and verify numerical parity."""
    num_features = sample_batch.shape[1]
    initial_type = [("input", FloatTensorType([None, num_features]))]
    model.feature_names = None

    onnx_model = convert_xgboost(
        model,
        initial_types=initial_type,
        target_opset=15,
        options={id(model): {"zipmap": False}},
    )
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    ort_session = ort.InferenceSession(
        onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
    )

    xgb_prob_pos = model.predict(xgb.DMatrix(sample_batch))
    ort_outputs = ort_session.run(None, {"input": sample_batch})
    ort_prob_pos = ort_outputs[1][:, 1]

    np.testing.assert_allclose(xgb_prob_pos, ort_prob_pos, rtol=1e-03, atol=1e-05)
    print("ONNX verification successful!")


def main() -> None:
    """Select best MLflow model, evaluate on test split, and export to ONNX."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    best_version, best_val_pr_auc = select_best_version(client)
    print(
        f"Selected Version {best_version.version} (Val PR-AUC: {best_val_pr_auc:.4f})"
    )

    model = mlflow.xgboost.load_model(f"runs:/{best_version.run_id}/model")

    # 3. Load test data matching the imbalanced distribution (replace with real test set)
    _, _, X_test, y_test = get_splits()
    X_test = np.ascontiguousarray(X_test, dtype=np.float32)

    probs = model.predict(xgb.DMatrix(X_test))
    test_pr_auc = float(average_precision_score(y_test, probs))

    print(f"Test PR-AUC: {test_pr_auc:.4f}")

    client.log_metric(best_version.run_id, "test_pr_auc", test_pr_auc)

    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")
    export_and_verify_onnx(model, X_test[:5], onnx_path)

    mlflow.artifacts.download_artifacts(
        run_id=best_version.run_id, artifact_path="labels.json", dst_path=OUTPUT_DIR
    )
    client.set_registered_model_alias(MODEL_NAME, "champion", best_version.version)

    metadata = {
        "model_name": MODEL_NAME,
        "version": best_version.version,
        "run_id": best_version.run_id,
        "num_features": int(X_test.shape[1]),
        "val_pr_auc": best_val_pr_auc,
        "test_pr_auc": test_pr_auc,
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)


if __name__ == "__main__":
    main()
