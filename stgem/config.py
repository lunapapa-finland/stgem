# Device to be used by torch
device = "cpu"

import numpy as np
import torch


def set_seed(n):
    np.random.seed(n)
    torch.manual_seed(n)
