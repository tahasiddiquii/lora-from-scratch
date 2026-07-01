"""Numerical gradient checking.

A wrong gradient still trains, just badly, so bugs hide. This compares the
analytical gradients for a chosen trainable set against central finite differences
and returns the maximum relative error. Agreement to about 1e-6 means the backprop,
including the low-rank adapter path, is correct.
"""

from __future__ import annotations

import numpy as np

from lora_scratch.model import Classifier


def grad_check(model: Classifier, x: np.ndarray, y: np.ndarray, trainable: str, eps: float = 1e-5) -> float:
    names = model.names(trainable)
    analytic = model.grads(x, y)
    ga = np.concatenate([analytic[n].ravel() for n in names])

    theta = model.get_flat(names)
    numeric = np.zeros_like(theta)
    for i in range(theta.size):
        up = theta.copy()
        up[i] += eps
        model.set_flat(names, up)
        loss_up = model.loss(x, y)

        down = theta.copy()
        down[i] -= eps
        model.set_flat(names, down)
        loss_down = model.loss(x, y)

        numeric[i] = (loss_up - loss_down) / (2 * eps)

    model.set_flat(names, theta)  # restore
    denom = np.maximum(1e-8, np.abs(ga) + np.abs(numeric))
    return float(np.max(np.abs(ga - numeric) / denom))
