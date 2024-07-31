import random

import numpy as np
import torch

class RandomNumberGenerator:
    """For consistent results, wrap Python's, Numpy's, and Torch's random
    number generators into a single class that is initializable with a single
    integer seed. Supports setting the random number generator state for
    returning to a previous state."""

    def __init__(self, seed=None):
        if seed is None:
            # Select a random seed.
            seed = random.randint(0, 2**15)

        self.seed = seed
        self.reset()
    
    def reset(self):
        self.rng_python = random.Random(self.seed)
        self.rng_numpy = np.random.default_rng(self.seed)
        self.rng_torch = torch.Generator()
        self.rng_torch.manual_seed(self.seed)
    
    def get_rng(self, rng_id):
        match rng_id.lower():
            case "python":
                rng = self.rng_python
            case "numpy":
                rng = self.rng_numpy
            case "torch":
                rng = self.rng_torch
            case _:
                raise ValueError("Unknown random number generator id '{}'.".format(rng_id))
        
        return rng
    
    def get_state(self):
        state_python = self.rng_python.getstate()
        state_numpy = self.rng_numpy.__getstate__()
        state_torch = self.rng_torch.get_state()
        
        return (state_python, state_numpy, state_torch)
    
    def set_state(self, state):
        self.rng_python.setstate(state[0])
        self.rng_numpy.__setstate__(state[1])
        self.rng_torch.set_state(state[2])
    