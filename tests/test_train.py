import numpy as np

from lora_scratch.data import task_a, task_b
from lora_scratch.train import adapt_full, adapt_lora, adapt_probe, pretrain


def test_pretrain_learns_task_a():
    base = pretrain(task_a(600, seed=0))
    assert base.accuracy(*_xy(task_a(300, seed=100))) >= 0.90


def test_lora_learns_task_b():
    base = pretrain(task_a(600, seed=0))
    lora = adapt_lora(base, task_b(600, seed=1))
    assert lora.accuracy(*_xy(task_b(300, seed=101))) >= 0.90


def test_lora_leaves_base_body_untouched():
    base = pretrain(task_a(600, seed=0))
    before = base.W1.copy()
    adapt_lora(base, task_b(600, seed=1))
    # adapting must not mutate the shared base body (deepcopy inside adapt_*)
    assert np.array_equal(base.W1, before)


def test_full_and_probe_run():
    base = pretrain(task_a(400, seed=0))
    assert adapt_full(base, task_b(400, seed=1)) is not None
    assert adapt_probe(base, task_b(400, seed=1)) is not None


def _xy(ds):
    return ds.x, ds.y
