from math import pi

import pandas as pd

from stgem.features import *
from stgem.generator.ogan.generator import OGAN
from stgem.generator.ogan.model import OGAN_Model
from stgem.monitor.stl import STLRobustness
from stgem.systems.matlab import Matlab
from stgem.task import falsify

ogan_parameters = {"fitness_coef": 0.95,
                   "train_delay": 1,
                   "N_candidate_tests": 1,
                   "reset_each_training": True
                   }

ogan_model_parameters = {
    "dense": {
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
        "discriminator_mlm": "DiscriminatorNetwork",
        "discriminator_mlm_parameters": {
            "hidden_neurons": [128, 128, 128],
            "hidden_activation": "leaky_relu"
        },
        "train_settings_init": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32},
        "train_settings": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32}
    }
}


def get_sut():
    # TODO: Use the mode argument to select the ranges.
    # ARCH-COMP
    roll_range = [0.2 * pi, 0.2833 * pi]
    pitch_range = [-0.4 * pi, -0.35 * pi]
    yaw_range = [-0.375 * pi, -0.125 * pi]
    # PART-X
    """
    roll_range = [0.2*pi, 0.2833*pi]
    pitch_range = [-0.5*pi, -0.54*pi]
    yaw_range = [0.25*pi, 0.375*pi]
    """
    # FULL
    """
    roll_range = [-pi, pi]
    pitch_range = [-pi, pi]
    yaw_range = [-pi, pi]
    """

    return Matlab(model_file="models/f16/run_f16",
                  init_model_file="models/f16/init_f16",
                  simulation_time=15,
                  ifv=FeatureVector(name="inputs", features=[
                      Real(name="ROLL", min_value=roll_range[0], max_value=roll_range[1]),
                      Real(name="PITCH", min_value=pitch_range[0], max_value=pitch_range[1]),
                      Real(name="YAW", min_value=yaw_range[0], max_value=yaw_range[1]),
                  ]),
                  ofv=FeatureVector(name="outputs", features=[
                      Signal(name="ALTITUDE", min_value=0, max_value=4040)
                  ])
                  )


def test_f16():
    ce, all, tester = falsify(
        sut=get_sut(),
        formula=STLRobustness(formula="always[0,15] ALTITUDE > 0",
                              default_scale=True,
                              default_strict_horizon_check=True),
        n=300,
        exploit_generator=OGAN(
            parameters=ogan_parameters,
            model=OGAN_Model(ogan_model_parameters)
        )
    )
    pd.set_option('display.max_rows', None)
    print(all)
