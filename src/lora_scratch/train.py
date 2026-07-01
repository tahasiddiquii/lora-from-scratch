"""Pretraining and the three adaptation strategies.

`pretrain` fits the full model (body plus head) on task A. Each `adapt_*` starts
from that pretrained body and fits task B a different way: `probe` trains only a
fresh head on the frozen body, `lora` adds a low-rank adapter to the body and
trains that plus the head, and `full` unfreezes the whole body. All training is
deterministic full-batch gradient descent.
"""

from __future__ import annotations

from copy import deepcopy

from lora_scratch.data import DIM, Dataset
from lora_scratch.model import Classifier

HIDDEN = 64
EPOCHS = 500
LR = 1.0
HEAD_SEED = 7
LORA_SEED = 9


def train(model: Classifier, dataset: Dataset, trainable: str, epochs: int = EPOCHS, lr: float = LR) -> Classifier:
    names = model.names(trainable)
    for _ in range(epochs):
        g = model.grads(dataset.x, dataset.y)
        for n in names:
            setattr(model, n, getattr(model, n) - lr * g[n])
    return model


def pretrain(dataset: Dataset, seed: int = 0, epochs: int = EPOCHS, lr: float = LR) -> Classifier:
    model = Classifier(DIM, HIDDEN, len(dataset.classes), seed=seed)
    return train(model, dataset, "pretrain", epochs, lr)


def _fresh_body_for(base: Classifier, dataset: Dataset) -> Classifier:
    model = deepcopy(base)
    model.disable_lora()
    model.set_task_head(len(dataset.classes), seed=HEAD_SEED)
    return model


def adapt_probe(base: Classifier, dataset: Dataset, epochs: int = EPOCHS, lr: float = LR) -> Classifier:
    model = _fresh_body_for(base, dataset)
    return train(model, dataset, "probe", epochs, lr)


def adapt_full(base: Classifier, dataset: Dataset, epochs: int = EPOCHS, lr: float = LR) -> Classifier:
    model = _fresh_body_for(base, dataset)
    return train(model, dataset, "full", epochs, lr)


def adapt_lora(base: Classifier, dataset: Dataset, rank: int = 2, alpha: float = 2.0, epochs: int = EPOCHS, lr: float = LR) -> Classifier:
    model = _fresh_body_for(base, dataset)
    model.enable_lora(rank, alpha, seed=LORA_SEED)
    return train(model, dataset, "lora", epochs, lr)
