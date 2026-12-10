"""
Classifier Training library.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import mlflow
import mlflow.pytorch
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

MODEL_NAME = "oxford_pets_classifier"
NUM_CLASSES = 37
SEED = 42


class ImageNetNormalize(nn.Module):
    """Normalizes the images."""

    def __init__(self, weights=models.MobileNet_V2_Weights.IMAGENET1K_V1):
        super().__init__()

        statistics = weights.transforms()

        mean = torch.tensor(statistics.mean).view(1, 3, 1, 1)
        std = torch.tensor(statistics.std).view(1, 3, 1, 1)

        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return (x - self.mean) / self.std


def build_model():
    """Build the lightweight model, freeze feature extractor, update classifier head."""

    # get backbone with weights
    backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freze parameters
    for param in backbone.parameters():
        param.requires_grad = False

    # Create classifier head
    in_features = backbone.classifier[1].in_features
    backbone.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

    return nn.Sequential(ImageNetNormalize(), backbone)


def train_and_eval(
    model, train_loader, val_loader, optimizer, criterion, epochs, trial=None
):
    """Training function."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    best_val_acc = 0.0

    for epoch in range(epochs):
        # Train batch
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)

        train_acc = train_correct / train_total

        # Eval batch
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total

        # Log metrics to MLflow
        mlflow.log_metrics(
            {
                "train_loss": train_loss / train_total,
                "train_acc": train_acc,
                "val_loss": val_loss / val_total,
                "val_acc": val_acc,
            },
            step=epoch,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        # Optuna pruning check
        if trial is not None:
            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return best_val_acc


def objective(trial, train_set, val_set):
    """Optuna objective function for sampling hyperparameters."""

    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

    run_name = f"trial_{trial.number}_batch_size{batch_size}_lr{lr:.4f}"

    # MLflow run for each trial
    with mlflow.start_run(run_name=run_name, nested=True):
        mlflow.log_params(
            {
                "lr": lr,
                "batch_size": batch_size,
                "seed": SEED,
                "model_name": "mobilenet_v2",
                "dataset": "OxfordIIITPet",
            }
        )

        torch.manual_seed(SEED)
        model = build_model()
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr
        )
        criterion = nn.CrossEntropyLoss()

        return train_and_eval(
            model, train_loader, val_loader, optimizer, criterion, epochs=3, trial=trial
        )


def main():
    # Set tracking URI from environment variable or default SQLite database
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MODEL_NAME)

    torch.manual_seed(SEED)

    transform = transforms.Compose(
        [transforms.Resize((224, 224)), transforms.ToTensor()]
    )

    dataset = datasets.OxfordIIITPet(
        root="./data", split="trainval", download=True, transform=transform
    )
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(
        dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED)
    )

    class_names = dataset.classes

    with mlflow.start_run(run_name="optuna_study_parent"):  # Parent study run
        sampler = TPESampler(seed=SEED)
        pruner = MedianPruner()
        study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner
        )

        study.optimize(lambda trial: objective(trial, train_set, val_set), n_trials=5)

        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_val_acc", study.best_value)

        trials_df = study.trials_dataframe()

        csv_path = "optuna_trials_report.csv"
        trials_df.to_csv(csv_path, index=False)

        mlflow.log_artifact(csv_path, artifact_path="study_reports")

        # Keep champion configuration and log model
        best_lr = study.best_params["lr"]
        best_batch_size = study.best_params["batch_size"]

        with mlflow.start_run(run_name="best_champion_run", nested=True):
            torch.manual_seed(SEED)
            champion_model = build_model()
            train_loader = DataLoader(
                train_set, batch_size=best_batch_size, shuffle=True
            )
            val_loader = DataLoader(val_set, batch_size=best_batch_size, shuffle=False)

            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, champion_model.parameters()),
                lr=best_lr,
            )
            criterion = nn.CrossEntropyLoss()

            final_val_acc = train_and_eval(
                champion_model, train_loader, val_loader, optimizer, criterion, epochs=5
            )
            mlflow.log_metric("champion_val_acc", final_val_acc)

            # Log class labels as JSON artifact
            class_dict = {i: name for i, name in enumerate(class_names)}
            mlflow.log_dict(class_dict, "labels.json")

            # Input example
            input_example = torch.randn(1, 3, 224, 224).numpy()

            # Log model with pickle format
            mlflow.pytorch.log_model(
                pytorch_model=champion_model,
                artifact_path="model",
                registered_model_name=MODEL_NAME,
                serialization_format="pickle",
                input_example=input_example,
            )


if __name__ == "__main__":
    main()
