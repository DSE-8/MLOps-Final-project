"""
Classifier Training library.
"""

from dataclasses import dataclass
import os
import tempfile
import torch
import mlflow
import mlflow.pytorch
import mlflow.xgboost
from mlflow.tracking import MlflowClient
from mlflow.entities import Metric
import time
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from optuna.integration import XGBoostPruningCallback
from sklearn.metrics import average_precision_score, log_loss
import xgboost as xgb
import numpy as np

from mylib.data import SEED, get_splits

MODEL_NAME = "XGBoost_classifier"
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class DatasetSplits:
    """Container for train/validation arrays to keep function signatures clean."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray


def build_model(params: dict, early_stopping_rounds: int = 30) -> xgb.XGBClassifier:
    """Build the binary XGBoost classifier with given hyperparameters."""
    default_params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": DEVICE,
        "early_stopping_rounds": early_stopping_rounds,
        "random_state": SEED,
    }
    default_params.update(params)
    return xgb.XGBClassifier(**default_params)


def train_and_eval(
    model: xgb.XGBClassifier, data: DatasetSplits, trial: optuna.Trial | None = None
) -> float:
    """Training and evaluation with fast batch MLflow logging and Optuna pruning."""
    callbacks = (
        [XGBoostPruningCallback(trial, "validation_0-aucpr")]
        if trial is not None
        else []
    )
    model.set_params(callbacks=callbacks)
    model.fit(
        data.X_train,
        data.y_train,
        eval_set=[(data.X_val, data.y_val)],
        verbose=False,
    )

    train_probs = model.predict_proba(data.X_train)[:, 1]
    val_probs = model.predict_proba(data.X_val)[:, 1]
    val_pr_auc = float(average_precision_score(data.y_val, val_probs))

    # Batch-log step-by-step boosting metrics
    evals_result = model.evals_result()
    client = MlflowClient()
    run_id = mlflow.active_run().info.run_id
    now_ms = int(time.time() * 1000)

    step_metrics = [
        Metric(key="val_aucpr_step", value=score, timestamp=now_ms, step=step)
        for step, score in enumerate(evals_result["validation_0"]["aucpr"])
    ]
    client.log_batch(run_id=run_id, metrics=step_metrics)

    mlflow.log_metrics(
        {
            "train_loss": float(log_loss(data.y_train, train_probs)),
            "train_pr_auc": float(average_precision_score(data.y_train, train_probs)),
            "val_loss": float(log_loss(data.y_val, val_probs)),
            "val_pr_auc": val_pr_auc,
            "best_iteration": getattr(model, "best_iteration", model.n_estimators),
        }
    )
    return val_pr_auc


def objective(
    trial: optuna.Trial, data: DatasetSplits, default_pos_weight: float
) -> float:
    """Optuna objective function for sampling hyperparameters."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float(
            "scale_pos_weight", 1.0, max(1.0, default_pos_weight * 1.5), log=True
        ),
    }

    run_name = f"trial_{trial.number}_depth{params['max_depth']}_lr{params['learning_rate']:.4f}"

    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.log_params(
            {
                **params,
                "seed": SEED,
                "model_name": "xgboost",
                "dataset": "imbalanced_binary_tabular",
            }
        )
        return train_and_eval(build_model(params), data, trial=trial)


def log_champion_run(best_params: dict, data: DatasetSplits) -> None:
    """Train final champion model, log metrics, and register in MLflow."""
    with mlflow.start_run(run_name="best_champion_run", nested=True):
        mlflow.log_params(best_params)

        champion_model = build_model(best_params)
        final_val_pr_auc = train_and_eval(champion_model, data)
        mlflow.log_metric("champion_val_pr_auc", final_val_pr_auc)

        class_names = ["negative", "positive"]
        mlflow.log_dict(dict(enumerate(class_names)), "labels.json")

        mlflow.xgboost.log_model(
            xgb_model=champion_model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            input_example=data.X_train[:1],
        )


def main() -> None:
    """Run Optuna hyperparameter study and register champion model."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MODEL_NAME)
    torch.manual_seed(SEED)

    data = DatasetSplits(*get_splits())
    num_neg = int(np.sum(data.y_train == 0))
    num_pos = int(np.sum(data.y_train == 1))
    default_pos_weight = float(num_neg / max(num_pos, 1))

    with mlflow.start_run(run_name="optuna_study_parent"):
        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=SEED),
            pruner=MedianPruner(),
        )
        study.optimize(
            lambda trial: objective(trial, data, default_pos_weight),
            n_trials=15,
        )

        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_val_pr_auc", study.best_value)

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "optuna_trials_report.csv")
            study.trials_dataframe().to_csv(csv_path, index=False)
            mlflow.log_artifact(csv_path, artifact_path="study_reports")

        log_champion_run(study.best_params.copy(), data)


if __name__ == "__main__":
    main()
