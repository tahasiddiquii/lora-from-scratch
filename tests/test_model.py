import numpy as np

from lora_scratch.data import DIM
from lora_scratch.model import Classifier


def test_lora_starts_as_identity():
    # with B1 initialized to zero, the effective weight equals the base weight
    m = Classifier(DIM, 8, 3, seed=0)
    base_w = m._w1_eff().copy()
    m.enable_lora(2, 2.0, seed=1)
    assert np.allclose(m._w1_eff(), base_w)


def test_param_counts_lora_smaller_than_full():
    m = Classifier(DIM, 64, 2, seed=0)
    m.enable_lora(2, 2.0, seed=1)
    assert m.param_count("lora") < m.param_count("full")


def test_trainable_names():
    m = Classifier(DIM, 8, 2, seed=0)
    m.enable_lora(2, 2.0, seed=1)
    assert m.names("lora") == ["A1", "B1", "Wh", "bh"]
    assert m.names("probe") == ["Wh", "bh"]
    assert m.names("full") == ["W1", "b1", "Wh", "bh"]


def test_forward_and_accuracy_run():
    m = Classifier(DIM, 8, 2, seed=0)
    x = np.random.default_rng(0).normal(size=(5, DIM))
    y = np.array([0, 1, 0, 1, 0])
    assert m.predict(x).shape == (5,)
    assert 0.0 <= m.accuracy(x, y) <= 1.0


def test_get_set_flat_roundtrip():
    m = Classifier(DIM, 8, 2, seed=0)
    names = m.names("full")
    flat = m.get_flat(names)
    m.set_flat(names, flat)
    assert np.allclose(m.get_flat(names), flat)
