"""Typed Pydantic v2 request/response schemas for the TENSORIX REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

__all__ = [
    "DatasetImportRequest",
    "ErrorResponse",
    "ExperimentCompareRequest",
    "ExperimentCreateRequest",
    "InferenceRequest",
    "LayerSpec",
    "ModelSpec",
    "TrainingConfig",
    "TrainingStartRequest",
]


class ErrorResponse(BaseModel):
    error: str
    detail: str


class LayerSpec(BaseModel):
    type: str = Field(..., min_length=1, max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)


class ModelSpec(BaseModel):
    layers: list[LayerSpec] = Field(..., min_length=1, max_length=64)
    input_shape: list[int] | None = None


class DatasetImportRequest(BaseModel):
    id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    name: str = Field(..., min_length=1, max_length=128)
    task_type: Literal["regression", "binary_classification", "multiclass"]
    features: list[list[float]] = Field(..., min_length=1)
    targets: list[Any] = Field(..., min_length=1)


class TrainingConfig(BaseModel):
    epochs: int = Field(default=10, ge=1, le=500)
    batch_size: int = Field(default=16, ge=1, le=1024)
    learning_rate: float = Field(default=0.01, gt=0.0, le=10.0)
    optimizer: Literal["sgd", "adam", "adamw", "rmsprop", "adagrad"] = "adam"
    loss: Literal["mse", "l1", "bce_with_logits", "cross_entropy"] = "mse"
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    val_split: float = Field(default=0.2, ge=0.0, lt=0.9)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    max_grad_norm: float | None = Field(default=None, gt=0.0, le=1000.0)
    scheduler: Literal["none", "step", "cosine"] = "none"


class ExperimentCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    dataset_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    architecture: ModelSpec
    hyperparams: TrainingConfig = Field(default_factory=TrainingConfig)


class ExperimentCompareRequest(BaseModel):
    experiment_ids: list[str] = Field(..., min_length=2, max_length=20)


class TrainingStartRequest(BaseModel):
    experiment_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{1,64}$")


class InferenceRequest(BaseModel):
    inputs: list[Any] = Field(..., min_length=1)
