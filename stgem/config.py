# Device to be used by torch
device = "cpu"

# Evaluation assertions
assertions = True

import numpy as np
import torch


def set_seed(n):
    np.random.seed(n)
    torch.manual_seed(n)
