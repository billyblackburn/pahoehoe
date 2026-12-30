"""pahoe_workloads.features — Leakage-safe, GPU-accelerated Arrow feature pipelines.

Strictly separates `fit(train)` from `transform(test)`, serializes all learned
state and provenance receipts as JSON, and runs numeric & hashing transforms on
Vulkan GPU over `pahoe.arrow.Column`.
"""

from .base import FitReceipt, NotFittedError, Transformer
from .pipeline import FeaturePipeline
from .transforms import (
    Clipper,
    HashEncoder,
    Log1p,
    MinMaxScaler,
    MissingIndicator,
    NumericImputer,
    StandardScaler,
    TopKOneHot,
)

__all__ = [
    "Clipper",
    "FeaturePipeline",
    "FitReceipt",
    "HashEncoder",
    "Log1p",
    "MinMaxScaler",
    "MissingIndicator",
    "NotFittedError",
    "NumericImputer",
    "StandardScaler",
    "TopKOneHot",
    "Transformer",
]
