# Device to be used by torch
device = "cpu"

# Enforce maximum limit on resources and goals. This is enforced only if
# __debug__ is True and force_maximum_limit > 0.
force_maximum_limit = 0

import numpy as np
import torch

def set_seed(n):
    np.random.seed(n)
    torch.manual_seed(n)

