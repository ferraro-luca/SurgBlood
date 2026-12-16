"""Reproducibility helper shared by the training scripts (--seed)."""
import os
import random

import numpy as np
import torch


def seed_everything(seed):
    """Fix every RNG used in training. seed=None keeps the old, unseeded behaviour.

    DataLoader workers derive their seeds from torch's main RNG, and the datasets only use
    torch's RNG (clip-consistent augmentation), so shuffling, the 50/50 sampler and the
    augmentation become reproducible. A few CUDA kernels remain non-deterministic.
    """
    if seed is None:
        return
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Seed fissato: {seed}")
