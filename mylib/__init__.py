"""
Classificator library of the MLOps lab (business logic shared by the CLI and the API).
"""

# mylib/__init__.py
from . import classifier

__version__ = "0.1.0"
__author__ = "Diego Suarez Etulain"

# print(f"Loading {__name__} version {__version__}")

__all__ = ["classifier", "__version__"]
