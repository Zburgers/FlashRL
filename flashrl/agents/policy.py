"""Turn a trained network into the compact form the page can run by itself."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from typing import Any

import numpy as np
from torch import nn


def page_policy(
    layers: Sequence[nn.Module], mode: str, epsilon: float = 0.0, explore_run: float = 1 / 3
) -> dict[str, Any]:
    """Export a plain stack of linear layers with one kind of activation between them."""

    linear = [layer for layer in layers if isinstance(layer, nn.Linear)]
    activations = {type(layer) for layer in layers if not isinstance(layer, nn.Linear)}
    if activations not in ({nn.Tanh}, {nn.ReLU}):
        raise ValueError(f"The page supports only all-Tanh or all-ReLU networks, not {activations}")
    values = [
        tensor.detach().cpu().numpy().astype(np.float32).ravel()
        for layer in linear
        for tensor in (layer.weight, layer.bias)
    ]
    return {
        "kind": "net",
        "mode": mode,
        "epsilon": epsilon,
        "exploreRun": explore_run,
        "activation": "tanh" if activations == {nn.Tanh} else "relu",
        "sizes": [linear[0].in_features, *(layer.out_features for layer in linear)],
        "weights": base64.b64encode(np.concatenate(values).tobytes()).decode("ascii"),
    }
