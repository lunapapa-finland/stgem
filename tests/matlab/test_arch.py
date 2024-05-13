import pandas as pd

from stgem.monitor.stl import STLRobustness
from stgem.generator.ogan import OGAN, OGAN_Model
from stgem.task import falsify

from models.config import get_requirement, get_sut, benchmarks, requirements

ogan_parameters = {"fitness_coef": 0.95,
                   "train_delay": 1,
                   "N_candidate_tests": 1,
                   "reset_each_training": True
                   }

ogan_model_parameters = {
    "convolution": {
        "optimizer": "Adam",
        "discriminator_lr": 0.001,
        "discriminator_betas": [0.9, 0.999],
        "generator_lr": 0.0001,
        "generator_betas": [0.9, 0.999],
        "noise_batch_size": 8192,
        "generator_loss": "MSE,Logit",
        "discriminator_loss": "MSE,Logit",
        "generator_mlm": "GeneratorNetwork",
        "generator_mlm_parameters": {
            "noise_dim": 20,
            "hidden_neurons": [128, 128, 128],
            "hidden_activation": "leaky_relu"
        },
        "discriminator_mlm": "DiscriminatorNetwork1dConv",
        "discriminator_mlm_parameters": {
            "feature_maps": [16, 16],
            "kernel_sizes": [[2, 2], [2, 2]],
            "convolution_activation": "leaky_relu",
            "dense_neurons": 128
        },
        "train_settings_init": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32},
        "train_settings": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32}
    }
}

def test_arch():
    # Test that all ARCH-COMP benchmarks work.
    for benchmark in benchmarks:
        for requirement in requirements[benchmark]:
            print(benchmark, requirement)
            formulas, strict_horizon_check, mode = get_requirement(benchmark, requirement)
            sut = get_sut(benchmark, mode)
            ce, all, tester = falsify(
                sut=sut,
                formula=STLRobustness(formula=formulas[0], default_strict_horizon_check=strict_horizon_check, default_scale=True),
                n=10,
                exploit_generator="Random"
            )
        pd.set_option("display.max_rows", None)
        print(all)

def test_matlab():
    # Just test the Matlab class.
    formulas, strict_horizon, mode = get_requirement("AT", "AT1")
    sut = get_sut("AT")
    ce, all, tester = falsify(
        sut=sut,
        formula=STLRobustness(formula=formulas[0], default_strict_horizon_check=strict_horizon, default_scale=True),
        n=10,
        exploit_generator='Random'
    )
    print(all)

