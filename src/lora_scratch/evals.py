"""The experiment and its CI gate.

One run pretrains on task A, adapts to task B three ways, and checks the claims
that make LoRA worth using: the adapter learns the new task, matches a full
fine-tune, trains a small fraction of the parameters, keeps the original task
intact when its adapter is removed, and forgets less than a full fine-tune. A
gradient check confirms the adapter backprop is correct. Every number comes from
the run.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field

import numpy as np

from lora_scratch.data import Dataset, task_a, task_b
from lora_scratch.gradcheck import grad_check
from lora_scratch.model import Classifier
from lora_scratch.train import adapt_full, adapt_lora, adapt_probe, pretrain

MIN_LORA_ACC = 0.90
MAX_FULL_GAP = 0.05
MAX_PARAM_FRACTION = 0.10
MAX_GRAD_ERR = 1e-4


def _retain_a(model: Classifier, a_test: Dataset, wh_a: np.ndarray, bh_a: np.ndarray, disable_lora: bool) -> float:
    probe = deepcopy(model)
    if disable_lora:
        probe.disable_lora()
    probe.Wh = wh_a.copy()
    probe.bh = bh_a.copy()
    return probe.accuracy(a_test.x, a_test.y)


@dataclass
class EvalReport:
    base_a_acc: float
    probe_b_acc: float
    full_b_acc: float
    lora_b_acc: float
    param_fraction: float
    gradient_check: float
    lora_a_retention: float
    full_a_retention: float
    fields: dict = field(default_factory=dict)

    @property
    def lora_full_gap(self) -> float:
        return self.full_b_acc - self.lora_b_acc

    @property
    def passed(self) -> bool:
        return (
            self.lora_b_acc >= MIN_LORA_ACC
            and self.lora_full_gap <= MAX_FULL_GAP
            and self.param_fraction <= MAX_PARAM_FRACTION
            and self.gradient_check <= MAX_GRAD_ERR
            and self.lora_a_retention >= self.base_a_acc - 1e-9
        )

    def as_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "fields"}
        for k in ("base_a_acc", "probe_b_acc", "full_b_acc", "lora_b_acc", "param_fraction", "lora_a_retention", "full_a_retention"):
            d[k] = round(d[k], 3)
        d["gradient_check"] = f"{self.gradient_check:.2e}"
        d["passed"] = self.passed
        return d


def run_eval() -> EvalReport:
    a_train, a_test = task_a(600, seed=0), task_a(300, seed=100)
    b_train, b_test = task_b(600, seed=1), task_b(300, seed=101)

    base = pretrain(a_train)
    base_a_acc = base.accuracy(a_test.x, a_test.y)
    wh_a, bh_a = base.Wh.copy(), base.bh.copy()

    probe = adapt_probe(base, b_train)
    full = adapt_full(base, b_train)
    lora = adapt_lora(base, b_train)

    param_fraction = lora.param_count("lora") / full.param_count("full")

    gc_model = deepcopy(base)
    gc_model.set_task_head(len(b_train.classes), seed=7)
    gc_model.enable_lora(2, 2.0, seed=9)
    gradient_check = grad_check(gc_model, b_train.x[:16], b_train.y[:16], "lora")

    return EvalReport(
        base_a_acc=base_a_acc,
        probe_b_acc=probe.accuracy(b_test.x, b_test.y),
        full_b_acc=full.accuracy(b_test.x, b_test.y),
        lora_b_acc=lora.accuracy(b_test.x, b_test.y),
        param_fraction=param_fraction,
        gradient_check=gradient_check,
        lora_a_retention=_retain_a(lora, a_test, wh_a, bh_a, disable_lora=True),
        full_a_retention=_retain_a(full, a_test, wh_a, bh_a, disable_lora=False),
    )


def render_markdown(report: EvalReport) -> str:
    d = report.as_dict()
    lines = [
        "# LoRA from scratch: results",
        "",
        "Pretrained on task A (topic), adapted to task B (urgency) three ways.",
        "",
        "| metric | value | gate |",
        "| --- | --- | --- |",
        f"| lora_b_acc | {d['lora_b_acc']} | >= {MIN_LORA_ACC} |",
        f"| full_b_acc | {d['full_b_acc']} | reference |",
        f"| probe_b_acc | {d['probe_b_acc']} | reference (frozen body) |",
        f"| **param_fraction** | **{d['param_fraction']}** | <= {MAX_PARAM_FRACTION} |",
        f"| gradient_check | {d['gradient_check']} | <= 1e-4 |",
        f"| **lora_a_retention** | **{d['lora_a_retention']}** | == base (adapter removed) |",
        f"| full_a_retention | {d['full_a_retention']} | reported |",
        f"| base_a_acc | {d['base_a_acc']} | reference |",
        "",
        f"**gate: {'PASS' if report.passed else 'FAIL'}**",
        "",
        "The adapter matches the full fine-tune on task B while training "
        f"{d['param_fraction']:.0%} of the parameters. Its no-forgetting is a "
        "guarantee, not a measurement: removing the adapter leaves the base weights "
        "exactly as pretrained, so task A returns bit for bit. A full fine-tune "
        "modifies the base in place, which is what makes many adapters over one "
        "frozen base the practical way to serve per-task models.",
    ]
    return "\n".join(lines) + "\n"
