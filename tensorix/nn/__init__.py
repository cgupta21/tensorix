"""Neural network module, parameter, layer, activation, and init namespace."""

from __future__ import annotations

from tensorix.nn import functional, init
from tensorix.nn.containers import ModuleList, ParameterList, Sequential
from tensorix.nn.conv import Conv2d, conv2d
from tensorix.nn.layers import (
    GELU,
    Flatten,
    Identity,
    LeakyReLU,
    Linear,
    LogSoftmax,
    ReLU,
    Sigmoid,
    Softmax,
    Tanh,
)
from tensorix.nn.module import Module
from tensorix.nn.normalization import BatchNorm1d, BatchNorm2d, LayerNorm
from tensorix.nn.parameter import Parameter
from tensorix.nn.pool import (
    AdaptiveAvgPool2d,
    AvgPool2d,
    MaxPool2d,
    adaptive_avg_pool2d,
    avg_pool2d,
    max_pool2d,
)
from tensorix.nn.regularization import Dropout, Dropout2d, l1_penalty, l2_penalty
from tensorix.nn.vision import (
    capture_feature_maps,
    inspect_kernels,
    normalize_images,
    to_nchw,
)

__all__ = [
    "GELU",
    "AdaptiveAvgPool2d",
    "AvgPool2d",
    "BatchNorm1d",
    "BatchNorm2d",
    "Conv2d",
    "Dropout",
    "Dropout2d",
    "Flatten",
    "Identity",
    "LayerNorm",
    "LeakyReLU",
    "Linear",
    "LogSoftmax",
    "MaxPool2d",
    "Module",
    "ModuleList",
    "Parameter",
    "ParameterList",
    "ReLU",
    "Sequential",
    "Sigmoid",
    "Softmax",
    "Tanh",
    "adaptive_avg_pool2d",
    "avg_pool2d",
    "capture_feature_maps",
    "conv2d",
    "functional",
    "init",
    "inspect_kernels",
    "l1_penalty",
    "l2_penalty",
    "max_pool2d",
    "normalize_images",
    "to_nchw",
]
