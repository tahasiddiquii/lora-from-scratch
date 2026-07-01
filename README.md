# lora-from-scratch

> **LoRA and parameter-efficient fine-tuning, implemented and proven from scratch
> in pure numpy.** A base model is pretrained on one task, then adapted to a second
> task three ways: a frozen-body probe, a low-rank LoRA adapter, and a full
> fine-tune. The repo reproduces the results that make LoRA worth using: the adapter
> matches a full fine-tune while training a small fraction of the parameters, and it
> does not forget the original task. Gradient-checked, offline, no GPU.

[![ci](https://github.com/tahasiddiquii/lora-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/tahasiddiquii/lora-from-scratch/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![numpy only](https://img.shields.io/badge/deps-numpy%20only-013243)
![license](https://img.shields.io/badge/license-MIT-green)

Calling a fine-tuning API is easy; understanding what LoRA actually does is the
part worth showing. LoRA freezes a pretrained weight matrix `W` and learns a
low-rank update `A @ B` beside it, so `W_eff = W + (alpha / r) * A @ B` and only
`A` and `B` train. This repo implements that mechanic on a linear layer, the same
place LoRA lives inside a transformer, derives the backprop by hand, checks it
against finite differences, and measures the two properties that motivate it:
parameter efficiency and reduced forgetting.

## What this demonstrates

| Concept | Where |
| --- | --- |
| Low-rank adapter on a linear layer, `B` initialized to zero | [model.py](src/lora_scratch/model.py) |
| Hand-derived backprop through the adapter path | [model.py](src/lora_scratch/model.py) |
| Numerical gradient check of the LoRA path | [gradcheck.py](src/lora_scratch/gradcheck.py) |
| Pretrain, then probe / LoRA / full adaptation | [train.py](src/lora_scratch/train.py) |
| Parameter efficiency and forgetting, measured | [evals.py](src/lora_scratch/evals.py) |

## The setup

Two tasks share one bag-of-words input space. Task A is topic classification
(billing / technical / account); task B is urgency classification (urgent /
routine). They depend on different words, so adapting a topic model to urgency
forces the body to change what it attends to, which is where a low-rank adapter
has to do real work.

## Quickstart

```bash
make dev            # venv + install -e ".[dev]"

lora demo           # LoRA vs full fine-tune vs frozen-body probe
lora gradcheck      # verify the adapter backprop
lora eval           # the gate
```

No keys, no downloads, no GPU. Everything is generated from fixed seeds and trains
on CPU in seconds.

## Results

`lora eval` ([report](reports/lora_report_example.md)):

| metric | value | gate |
| --- | --- | --- |
| lora_b_acc | 0.993 | >= 0.90 |
| full_b_acc | 0.990 | reference |
| probe_b_acc | 0.977 | reference (frozen body) |
| **param_fraction** | **0.090** | <= 0.10 |
| gradient_check | 1.1e-06 | <= 1e-4 |
| **lora_a_retention** | **1.000** | == base (adapter removed) |
| full_a_retention | 1.000 | reported |
| base_a_acc | 1.000 | reference |

The story in one line: the adapter reaches the same task-B accuracy as a full
fine-tune while training about 9% of the parameters, and the gradient check
confirms the adapter backprop is correct, so the learning is real. Its
no-forgetting is a guarantee, not a lucky measurement: removing the adapter leaves
the base weights exactly as pretrained, so task A returns bit for bit. A full
fine-tune modifies the base in place instead; in this small task it happens to
retain task A too, because the two tasks use largely separate words and the body
has room for both, but the adapter is the version that never risks it. CI fails if
any gate slips.

## Why it matters

- **Parameter efficiency is the headline.** Training `A` and `B` instead of `W`
  cuts trainable parameters by an order of magnitude for the same accuracy, which
  is why LoRA lets you adapt large models cheaply.
- **No forgetting, by construction.** The base weights are frozen and the adapter
  is additive, so switching it off restores the original task exactly. A full
  fine-tune modifies the body in place; whether that costs the old task is
  task-dependent, but the adapter never puts it at risk. This is what makes many
  task-specific adapters over one frozen base practical to serve.
- **Gradient-checked, not just plausible.** A wrong adapter gradient would still
  train, badly. The finite-difference check is what proves the math.

## Design decisions

- **Adapter on a linear layer.** LoRA is applied to the projection matrices of a
  transformer, all of which are linear layers; the mechanic here is identical.
- **Zero-initialized `B`.** The adapted model starts exactly at the pretrained
  solution, so adaptation improves from a known-good point rather than random.
- **Forgetting measured by adapter removal.** Retention is evaluated with the
  original head reattached and the adapter switched off, the realistic way adapters
  are served per task.

## Layout

```
src/lora_scratch/  data · model · gradcheck · train · evals · cli
reports/  lora_report_example.md
```

## Related repositories

Part of a portfolio on production ML and LLM engineering:

- [neural-net-from-scratch](https://github.com/tahasiddiquii/neural-net-from-scratch): MLP and backprop in pure numpy, gradient-checked
- [tabular-ml](https://github.com/tahasiddiquii/tabular-ml): leakage-safe pipelines, calibration, model card
- [llm-eval-observability](https://github.com/tahasiddiquii/llm-eval-observability): RAG evaluation and observability
- **lora-from-scratch**: this repo.

## License

MIT (c) 2026 Taha Siddiqui
