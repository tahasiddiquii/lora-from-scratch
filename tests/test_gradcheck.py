from lora_scratch.data import task_a, task_b
from lora_scratch.gradcheck import grad_check
from lora_scratch.model import Classifier
from lora_scratch.train import pretrain


def _model_for(trainable: str) -> Classifier:
    base = pretrain(task_a(200, seed=0), epochs=30)
    base.set_task_head(2, seed=7)
    if trainable == "lora":
        base.enable_lora(2, 2.0, seed=9)
    return base


def test_lora_path_gradients_match():
    b = task_b(64, seed=1)
    err = grad_check(_model_for("lora"), b.x[:12], b.y[:12], "lora")
    assert err <= 1e-4


def test_full_path_gradients_match():
    b = task_b(64, seed=1)
    err = grad_check(_model_for("full"), b.x[:12], b.y[:12], "full")
    assert err <= 1e-4


def test_probe_path_gradients_match():
    b = task_b(64, seed=1)
    err = grad_check(_model_for("probe"), b.x[:12], b.y[:12], "probe")
    assert err <= 1e-4
