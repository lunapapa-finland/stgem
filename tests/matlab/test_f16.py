from stgem.generator.ogan.generator import OGAN
from stgem.generator.ogan.model import OGAN_Model
from stgem.monitor.stl import STLRobustness
from stgem.systems.matlab import Matlab
from stgem.task import falsify
from math import pi
import pandas as pd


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
            "hidden_neurons": [128,128,128],
            "hidden_activation": "leaky_relu"
        },
        "discriminator_mlm": "DiscriminatorNetwork",
        "discriminator_mlm_parameters": {
            "hidden_neurons": [128,128,128],
            "hidden_activation": "leaky_relu"
        },
        "train_settings_init": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32},
        "train_settings": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32}
    }
}

def get_sut():

    # TODO: Use the mode argument to select the ranges.
    # ARCH-COMP
    roll_range = [0.2*pi, 0.2833*pi]
    pitch_range = [-0.4*pi, -0.35*pi]
    yaw_range = [-0.375*pi, -0.125*pi]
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

    sut_parameters = {"model_file": "models/f16/run_f16",
                      "init_model_file": "models/f16/init_f16",
                      "input_type": "vector",
                      "output_type": "signal",
                      "inputs": ["ROLL", "PITCH", "YAW"],
                      "outputs": ["ALTITUDE"],
                      "input_range": [roll_range, pitch_range, yaw_range],
                      "output_range": [[0, 4040]], # Starting altitude defined in init_f16.m.
                      "initial_altitude": 4040, # Used by the Python SUTs.
                      "simulation_time": 15
                     }

    # NOTE: Is this something we should also support? Currently not supported
    # Uncomment to use the Python SUTs.
    """
    # Python 2
    sys.path.append(os.path.split(os.path.dirname(__file__))[-1])
    from f16_python_sut import F16GCAS_PYTHON2, F16GCAS_PYTHON3
    return F16GCAS_PYTHON2(sut_parameters)
    """

    """
    # Python 3
    sys.path.append(os.path.split(os.path.dirname(__file__))[-1])
    from f16_python_sut import F16GCAS_PYTHON2, F16GCAS_PYTHON3
    return F16GCAS_PYTHON3(sut_parameters)
    """

    return Matlab(sut_parameters)

def build_specification(selected_specification: str):
    # Notice that here the input is a vector.
    if selected_specification == "F16":
        specification = "always[0,15] ALTITUDE > 0"
        strict_horizon_check = True
    else:
        raise Exception("Unknown specification '{}'.".format(selected_specification))
    return specification, strict_horizon_check

def test_f16():
    spec, strict_horizon = build_specification('F16')
    ce, all, tester = falsify(
        sut=get_sut(),
        formula=STLRobustness(formula=spec, default_scale=True, default_strict_horizon_check=strict_horizon),
        n=300,
        exploit_generator=OGAN(
            parameters=ogan_parameters,
            model=OGAN_Model(ogan_model_parameters)
        )
    )
    pd.set_option('display.max_rows', None)
    print(all)