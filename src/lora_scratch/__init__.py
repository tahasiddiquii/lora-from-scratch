"""LoRA and parameter-efficient fine-tuning, implemented from scratch in numpy.

The base model is pretrained on one task, then adapted to a second task three ways:
a frozen-body linear probe, a low-rank LoRA adapter, and a full fine-tune. The
package reproduces the results that motivate LoRA in practice: the adapter matches
a full fine-tune while training a small fraction of the parameters, and because the
base weights are untouched it does not forget the original task.
"""

from lora_scratch.model import Classifier
from lora_scratch.train import adapt_full, adapt_lora, adapt_probe, pretrain

__all__ = ["Classifier", "adapt_full", "adapt_lora", "adapt_probe", "pretrain"]
__version__ = "0.1.0"
