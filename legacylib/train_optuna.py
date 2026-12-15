"""
Classifier Training library.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import mlflow
import mlflow.pytorch
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from optuna.integration import XGBoostPruningCallback
import xgboost as xgb

MODEL_NAME = "XGBoost"
NUM_CLASSES = 2
SEED = 42

def train_and_eval(model, dtrain, dval, params, num_boost_round, trial=None):
    """Training function."""

    callbacks = []
    if trial is not None:
        callbacks.append(XGBoostPruningCallback(trial, "val-error"))

    evals_result = {}
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")],
        evals_result=evals_result,
        callbacks=callbacks,
        verbose_eval=False,
    )

    best_val_acc = 0.0

    for step, (train_loss, train_err, val_loss, val_err) in enumerate(
        zip(
            evals_result["train"]["logloss"],
            evals_result["train"]["error"],
            evals_result["val"]["logloss"],
            evals_result["val"]["error"],
        )
    ):
        train_acc = 1.0 - train_err
        val_acc = 1.0 - val_err

        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            },
            step=step,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

    return best_val_acc, bst


def objective(trial, X_train, y_train, X_val, y_val):
    """Optuna objective function for sampling hyperparameters."""

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        "objective": "binary:logistic",
        "eval_metric": ["logloss", "error"],
        "tree_method": "hist",
        "seed": SEED,
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    }
    num_boost_round = trial.suggest_int("num_boost_round", 50, 300)

    run_name = f"trial_{trial.number}_depth{params['max_depth']}_lr{params['learning_rate']:.4f}"

    # MLflow run for each trial
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.log_params(
            {
                **params,
                "num_boost_round": num_boost_round,
                "model_name": "xgboost",
                "dataset": "tabular_binary",
            }
        )

        return train_and_eval(
            dtrain, dval, params, num_boost_round, trial=trial
        )


def main():
    # Set tracking URI from environment variable or default SQLite database
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MODEL_NAME)

    # Placeholder synthetic tabular dataset (replace with pd.read_csv(...) for real data)
    X, y = make_classification(
        n_samples=2000, n_features=20, n_informative=12, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    class_names = ["negative", "positive"]

    with mlflow.start_run(run_name="optuna_study_parent"):  # Parent study run
        sampler = TPESampler(seed=SEED)
        pruner = MedianPruner()
        study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner
        )

        study.optimize(
            lambda trial: objective(trial, X_train, y_train, X_val, y_val), n_trials=10
        )

        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_val_acc", study.best_value)

        trials_df = study.trials_dataframe()
        csv_path = "optuna_trials_report.csv"
        trials_df.to_csv(csv_path, index=False)
        mlflow.log_artifact(csv_path, artifact_path="study_reports")

        # Keep champion configuration and log model
        best_params = {
            "objective": "binary:logistic",
            "eval_metric": ["logloss", "error"],
            "tree_method": "hist",
            "seed": SEED,
            "learning_rate": study.best_params["learning_rate"],
            "max_depth": study.best_params["max_depth"],
            "subsample": study.best_params["subsample"],
            "colsample_bytree": study.best_params["colsample_bytree"],
        }
        best_num_boost_round = study.best_params["num_boost_round"]

        with mlflow.start_run(run_name="best_champion_run", nested=True):
            mlflow.log_params({**best_params, "num_boost_round": best_num_boost_round})

            final_val_acc, champion_model = train_and_eval(
                X_train,
                y_train,
                X_val,
                y_val,
                best_params,
                num_boost_round=best_num_boost_round,
            )
            mlflow.log_metric("champion_val_acc", final_val_acc)

            # Log class labels as JSON artifact
            class_dict = {i: name for i, name in enumerate(class_names)}
            mlflow.log_dict(class_dict, "labels.json")

            # Input example
            input_example = X_val[:1]

            # Log XGBoost model to MLflow Model Registry
            mlflow.xgboost.log_model(
                xgb_model=champion_model,
                artifact_path="model",
                registered_model_name=MODEL_NAME,
                input_example=input_example,
            )


if __name__ == "__main__":
    main()