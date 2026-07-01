"""Two related synthetic text tasks over one shared input space.

Task A is topic classification (billing / technical / account); Task B is urgency
classification (urgent / routine). Both are read from the same bag-of-words input,
but they depend on different words, so adapting a topic model to urgency requires
the body to shift what it attends to. That is exactly the setting where a low-rank
adapter has to do real work. Everything is generated from a fixed seed.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np

DIM = 64

TOPIC_WORDS = {
    "billing": ["invoice", "charge", "refund", "payment", "billing", "subscription"],
    "technical": ["error", "crash", "bug", "login", "server", "timeout"],
    "account": ["password", "profile", "email", "settings", "username", "account"],
}
URGENCY_WORDS = {
    "urgent": ["immediately", "asap", "critical", "urgent", "down", "blocked"],
    "routine": ["whenever", "sometime", "minor", "question", "routine", "later"],
}
FILLER = ["the", "please", "with", "about", "regarding", "team", "issue", "help", "case", "update"]

TOPICS = list(TOPIC_WORDS)
URGENCIES = list(URGENCY_WORDS)


@dataclass
class Dataset:
    x: np.ndarray  # (n, DIM)
    y: np.ndarray  # (n,)
    classes: list[str]


def _bucket(token: str) -> int:
    return int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "big") % DIM


def featurize(text: str) -> np.ndarray:
    vec = np.zeros(DIM, dtype=np.float64)
    for tok in re.findall(r"[a-z]+", text.lower()):
        vec[_bucket(tok)] += 1.0
    norm = np.linalg.norm(vec)
    return vec if norm == 0 else vec / norm


def _sentence(rng: np.random.Generator, topic: str, urgency: str) -> str:
    words = (
        list(rng.choice(TOPIC_WORDS[topic], size=2))
        + list(rng.choice(URGENCY_WORDS[urgency], size=2))
        + list(rng.choice(FILLER, size=3))
    )
    rng.shuffle(words)
    return " ".join(words)


def _make(rng: np.random.Generator, n: int, label_by: str) -> Dataset:
    rows, labels = [], []
    classes = TOPICS if label_by == "topic" else URGENCIES
    for _ in range(n):
        topic = TOPICS[rng.integers(len(TOPICS))]
        urgency = URGENCIES[rng.integers(len(URGENCIES))]
        rows.append(featurize(_sentence(rng, topic, urgency)))
        labels.append(TOPICS.index(topic) if label_by == "topic" else URGENCIES.index(urgency))
    return Dataset(x=np.array(rows), y=np.array(labels), classes=classes)


def task_a(n: int = 600, seed: int = 0) -> Dataset:
    """Topic classification (3 classes)."""
    return _make(np.random.default_rng(seed), n, "topic")


def task_b(n: int = 600, seed: int = 1) -> Dataset:
    """Urgency classification (2 classes)."""
    return _make(np.random.default_rng(seed), n, "urgency")
