"""A one-hidden-layer classifier with an optional low-rank (LoRA) adapter.

LoRA is applied exactly where it is applied in a transformer: to a linear weight
matrix. Here the matrix is the body projection `W1`. With the adapter enabled the
effective weight is `W1 + (alpha / r) * A1 @ B1`, and only `A1` and `B1` train
while `W1` stays frozen. `B1` initializes to zero so the adapted model starts
identical to the base, which is what lets adaptation begin from the pretrained
solution rather than a random one.
"""

from __future__ import annotations

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Classifier:
    def __init__(self, in_dim: int, hidden: int, n_classes: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.set_task_head(n_classes, seed=seed + 1)
        self.A1: np.ndarray | None = None
        self.B1: np.ndarray | None = None
        self.scale = 0.0

    # -- structure -----------------------------------------------------------
    def set_task_head(self, n_classes: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        hidden = self.W1.shape[1]
        self.Wh = rng.normal(0, np.sqrt(2.0 / hidden), size=(hidden, n_classes))
        self.bh = np.zeros(n_classes)

    def enable_lora(self, rank: int, alpha: float = 1.0, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        in_dim, hidden = self.W1.shape
        self.A1 = rng.normal(0, 0.01, size=(in_dim, rank))
        self.B1 = np.zeros((rank, hidden))  # start with no effect
        self.scale = alpha / rank

    def disable_lora(self) -> None:
        self.A1 = self.B1 = None
        self.scale = 0.0

    @property
    def lora_on(self) -> bool:
        return self.A1 is not None and self.B1 is not None

    def _w1_eff(self) -> np.ndarray:
        if self.lora_on:
            return self.W1 + self.scale * (self.A1 @ self.B1)
        return self.W1

    # -- forward / backward --------------------------------------------------
    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        z1 = x @ self._w1_eff() + self.b1
        h = np.maximum(z1, 0.0)
        logits = h @ self.Wh + self.bh
        return logits, {"x": x, "z1": z1, "h": h}

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        logits, _ = self.forward(x)
        p = _softmax(logits)
        return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

    def grads(self, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        logits, cache = self.forward(x)
        n = len(y)
        p = _softmax(logits)
        dlogits = p
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n

        dWh = cache["h"].T @ dlogits
        dbh = dlogits.sum(0)
        dh = dlogits @ self.Wh.T
        dz1 = dh * (cache["z1"] > 0)
        dW1_eff = cache["x"].T @ dz1
        db1 = dz1.sum(0)

        out = {"W1": dW1_eff, "b1": db1, "Wh": dWh, "bh": dbh}
        if self.lora_on:
            out["A1"] = self.scale * (dW1_eff @ self.B1.T)
            out["B1"] = self.scale * (self.A1.T @ dW1_eff)
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(x)
        return logits.argmax(axis=1)

    def accuracy(self, x: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(x) == y).mean())

    # -- parameter access (for training and gradient checking) ---------------
    def names(self, trainable: str) -> list[str]:
        if trainable in {"full", "pretrain"}:
            return ["W1", "b1", "Wh", "bh"]
        if trainable == "lora":
            return ["A1", "B1", "Wh", "bh"]
        if trainable == "probe":
            return ["Wh", "bh"]
        raise ValueError(f"unknown trainable set: {trainable}")

    def param_count(self, trainable: str) -> int:
        return int(sum(getattr(self, n).size for n in self.names(trainable)))

    def get_flat(self, names: list[str]) -> np.ndarray:
        return np.concatenate([getattr(self, n).ravel() for n in names])

    def set_flat(self, names: list[str], flat: np.ndarray) -> None:
        i = 0
        for n in names:
            arr = getattr(self, n)
            size = arr.size
            setattr(self, n, flat[i : i + size].reshape(arr.shape).copy())
            i += size
