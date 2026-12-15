"""
Shared dataset loading and splitting helpers.
"""

import numpy as np
import torch
from torch.utils.data import TensorDataset, Subset
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

SEED = 42


def to_numpy(data: Subset | TensorDataset) -> tuple[np.ndarray, np.ndarray]:
    """Safely extracts contiguous NumPy arrays from a TensorDataset or Subset."""
    if isinstance(data, Subset):
        X_tensor, y_tensor = data.dataset.tensors
        X_np = X_tensor[data.indices].detach().cpu().numpy()
        y_np = y_tensor[data.indices].detach().cpu().numpy()
    elif isinstance(data, TensorDataset):
        X_tensor, y_tensor = data.tensors
        X_np = X_tensor.detach().cpu().numpy()
        y_np = y_tensor.detach().cpu().numpy()
    else:
        raise TypeError(f"Expected TensorDataset or Subset, got {type(data)}")

    return np.ascontiguousarray(X_np), np.ascontiguousarray(y_np).ravel()


def get_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate stratified train and validation/test splits."""
    X, y = make_classification(
        n_samples=2000,
        n_features=20,
        n_informative=12,
        n_classes=2,
        weights=[0.90, 0.10],
        random_state=SEED,
    )
    indices = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, stratify=y, random_state=SEED
    )

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    X_train, y_train = to_numpy(Subset(dataset, train_idx))
    X_val, y_val = to_numpy(Subset(dataset, val_idx))
    return X_train, y_train, X_val, y_val
