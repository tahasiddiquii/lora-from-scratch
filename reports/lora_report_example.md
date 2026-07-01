# LoRA from scratch: results

Pretrained on task A (topic), adapted to task B (urgency) three ways.

| metric | value | gate |
| --- | --- | --- |
| lora_b_acc | 0.993 | >= 0.9 |
| full_b_acc | 0.99 | reference |
| probe_b_acc | 0.977 | reference (frozen body) |
| **param_fraction** | **0.09** | <= 0.1 |
| gradient_check | 1.05e-06 | <= 1e-4 |
| **lora_a_retention** | **1.0** | == base (adapter removed) |
| full_a_retention | 1.0 | reported |
| base_a_acc | 1.0 | reference |

**gate: PASS**

The adapter matches the full fine-tune on task B while training 9% of the parameters. Its no-forgetting is a guarantee, not a measurement: removing the adapter leaves the base weights exactly as pretrained, so task A returns bit for bit. A full fine-tune modifies the base in place, which is what makes many adapters over one frozen base the practical way to serve per-task models.
