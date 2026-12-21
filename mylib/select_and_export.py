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
from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
import pandas as pd
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
import xgboost as xgb

from mylib.data import get_splits

MODEL_NAME = "XGBoost_classifier"
OUTPUT_DIR = "./exported_model"
SEED = 42

update_registered_converter(
    xgb.XGBClassifier,
    "XGBoostXGBClassifier",
    calculate_linear_classifier_output_shapes,
    convert_xgboost,
    options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
)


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


def _build_initial_types(sample_df: pd.DataFrame) -> list[tuple]:
    """Define named ONNX input tensors matching each raw DataFrame column."""
    initial_types = []
    for col, dtype in sample_df.dtypes.items():
        if pd.api.types.is_numeric_dtype(dtype):
            initial_types.append((col, FloatTensorType([None, 1])))
        else:
            initial_types.append((col, StringTensorType([None, 1])))
    return initial_types


def _df_to_ort_inputs(sample_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert a DataFrame slice into named (N, 1) arrays for ONNX Runtime."""
    feed_dict = {}
    for col, dtype in sample_df.dtypes.items():
        if pd.api.types.is_numeric_dtype(dtype):
            feed_dict[col] = np.ascontiguousarray(
                sample_df[col].to_numpy(dtype=np.float32).reshape(-1, 1)
            )
        else:
            cleaned = sample_df[col].fillna("").astype(str).to_numpy(dtype=object)
            feed_dict[col] = cleaned.reshape(-1, 1)
    return feed_dict


def export_and_verify_onnx(
    model: Pipeline, sample_df: pd.DataFrame, onnx_path: str
) -> None:
    """Convert Pipeline to ONNX and verify numerical parity."""
    classifier = model.named_steps["classifier"]
    classifier.get_booster().feature_names = None

    initial_type = _build_initial_types(sample_df)

    onnx_model = convert_sklearn(
        model,
        initial_types=initial_type,
        target_opset={"": 15, "ai.onnx.ml": 3},
        options={id(classifier): {"zipmap": False}},
    )
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    ort_session = ort.InferenceSession(
        onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
    )

    xgb_prob_pos = model.predict_proba(sample_df)[:, 1]
    ort_outputs = ort_session.run(None, _df_to_ort_inputs(sample_df))
    ort_prob_pos = ort_outputs[1][:, 1]

    np.testing.assert_allclose(xgb_prob_pos, ort_prob_pos, rtol=1e-02, atol=1e-02)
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

    model = mlflow.sklearn.load_model(f"runs:/{best_version.run_id}/model")

    # 3. Load test data matching the imbalanced distribution (replace with real test set)
    _, _, X_test, y_test = get_splits()

    probs = model.predict_proba(X_test)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, probs))

    print(f"Test PR-AUC: {test_pr_auc:.4f}")

    client.log_metric(best_version.run_id, "test_pr_auc", test_pr_auc)

    onnx_path = os.path.join(OUTPUT_DIR, "model.onnx")
    export_and_verify_onnx(model, X_test.iloc[:5], onnx_path)

    mlflow.artifacts.download_artifacts(
        run_id=best_version.run_id, artifact_path="labels.json", dst_path=OUTPUT_DIR
    )
    client.set_registered_model_alias(MODEL_NAME, "champion", best_version.version)

    metadata = {
        "model_name": MODEL_NAME,
        "version": best_version.version,
        "run_id": best_version.run_id,
        "input_columns": list(X_test.columns),
        "num_features": int(X_test.shape[1]),
        "val_pr_auc": best_val_pr_auc,
        "test_pr_auc": test_pr_auc,
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)


if __name__ == "__main__":
    main()
