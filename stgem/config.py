# Device to be used by torch
device = "cpu"

# Enforce maximum budget
# Only used if __debug__ is True and force_maximum_budget>0
force_maximum_budget = 10

import numpy as np
import torch


def set_seed(n):
    np.random.seed(n)
    torch.manual_seed(n)
