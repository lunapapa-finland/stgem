import pandas as pd

from stgem.generator.ogan import OGAN, OGAN_Model
from stgem.monitor.stl import STLRobustness
from stgem.systems.matlab import Matlab
from stgem.task import falsify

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


def get_sut_AFC(mode="normal"):
    if mode == "normal":
        throttle_range = [0, 61.2]
    elif mode == "power":
        throttle_range = [61.2, 81.2]
    else:
        raise ValueError("Unknown mode '{}'.".format(mode))

    # Notice that the output MODE is never used in the requirements.
    sut_parameters = {"model_file": "models/afc/run_powertrain",
                      "init_model_file": "models/afc/init_powertrain",
                      "input_type": "piecewise constant signal",
                      "output_type": "signal",
                      "inputs": ["THROTTLE", "ENGINE"],
                      "outputs": ["MU", "MODE"],
                      "input_range": [throttle_range, [900, 1100]],
                      "output_range": [[-1, 1], [0, 1]],
                      "simulation_time": 50,
                      "time_slices": [5, 50],
                      "sampling_step": 0.01,
                      "idim": 2,
                      "odim": 2
                      }

    sut = Matlab(sut_parameters)
    sut.setup()
    return sut


def get_requirement_AFC27():
    E = 0.1  # Used in Ernst et al.
    rise = "(THROTTLE < 8.8) and (eventually[0,{}](THROTTLE > 40.0))".format(E)
    fall = "(THROTTLE > 40.0) and (eventually[0,{}](THROTTLE < 8.8))".format(E)
    specification = "always[11,50](({} or {}) -> always[1,5](|MU| < 0.008))".format(rise, fall)
    return STLRobustness(specification, default_strict_horizon_check=False, default_scale=True)


def get_requirement_AFC29():
    specification = "always[11,50](|MU| < 0.007)"
    return STLRobustness(specification, default_strict_horizon_check=True, default_scale=True)


def test_afc():
    ex, all, tester = falsify(sut=get_sut_AFC(),
                              formula=get_requirement_AFC29(),
                              n=300,
                              exploit_generator=OGAN(parameters=ogan_parameters,
                                                     model=OGAN_Model(ogan_model_parameters))
                              )

    pd.set_option('display.max_rows', None)
    print(all)
