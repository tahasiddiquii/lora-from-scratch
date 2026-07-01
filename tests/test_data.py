import numpy as np

from lora_scratch.data import DIM, featurize, task_a, task_b


def test_task_shapes_and_classes():
    a = task_a(50, seed=0)
    assert a.x.shape == (50, DIM)
    assert a.y.shape == (50,)
    assert set(a.classes) == {"billing", "technical", "account"}
    b = task_b(50, seed=1)
    assert set(b.classes) == {"urgent", "routine"}


def test_featurization_is_deterministic_and_normalized():
    v1 = featurize("please refund my invoice immediately")
    v2 = featurize("please refund my invoice immediately")
    assert np.allclose(v1, v2)
    assert abs(np.linalg.norm(v1) - 1.0) < 1e-9


def test_generation_is_seeded():
    assert np.allclose(task_a(30, seed=3).x, task_a(30, seed=3).x)
