import pandas as pd
from stgem.features import FeatureVector, Signal
from stgem.monitor.stl import STLRobustness
from stgem.generator.ogan import OGAN, OGAN_Model
from stgem.systems.matlab import Matlab
from stgem.task import falsify

mode = "stop_at_first_objective"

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


def get_sut(mode=None):
    sut_parameters = {"type": "simulink",
                      "model_file": "models/at/Autotrans_shift",
                      "input_type": "piecewise constant signal",
                      "output_type": "signal",
                      "inputs": ["THROTTLE", "BRAKE"],
                      "outputs": ["SPEED", "RPM", "GEAR"],
                      "input_range": [[0, 100], [0, 325]],
                      "output_range": [[0, 125], [0, 4800], [0, 4]],
                      "simulation_time": 30,
                      "time_slices": [5, 5],
                      "sampling_step": 0.01,
                      "idim": 2,
                      "odim": 3
                      }

    # sut = Matlab(sut_parameters)
    sut = Matlab(
        model_file='models/at/Autotrans_shift',
        simulation_time=30,
        inputs=FeatureVector(
            name='inputs',
            features=[
                Signal(
                    name='THROTTLE',
                    min_value=0, max_value=100,
                    # Sim time / time slices
                    N_control_points=int(30 / 5),
                    sampling_period=0.01,
                    synthesization_method='piecewise constant',
                    duration=30
                    ),
                Signal(
                    name='BRAKE',
                    min_value=0, max_value=325,
                    # Sim time / time slices
                    N_control_points=int(30 / 5),
                    sampling_period=0.01,
                    synthesization_method='piecewise constant',
                    duration=30
                    )
            ]
        ),
        outputs=FeatureVector(
            name='outputs',
            features=[
                Signal(name='SPEED', min_value=0, max_value=125),
                Signal(name='RPM', min_value=0, max_value=4800),
                Signal(name='GEAR', min_value=0, max_value=4)
            ]
        )
    )
    # TODO: Calling this should probably be handled elsewhere, probably in Testheuristic.setup()
    sut.setup()
    return sut


def build_specification(selected_specification):
    # Some ARCH-COMP specifications have requirements whose horizon is longer
    # than the output signal for some reason. Thus strict horizon check needs
    # to be disabled in some cases.
    #
    # The requirements ATX1* and ATX2 are from "Falsification of hybrid systems
    # using adaptive probabilistic search" by Ernst et al.
    if selected_specification == "AT1":
        specification = "always[0,20](SPEED < 120)"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification == "AT2":
        specification = "always[0,10](RPM < 4750)"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification.startswith("AT5"):
        G = int(selected_specification[-1])
        specification = "always[0,30]( ( GEAR != {0} and (eventually[0.001,0.1](GEAR == {0})) ) -> ( eventually[0.001,0.1]( always[0,2.5](GEAR == {0}) ) ) )".format(
            G)

        specifications = [specification]
        strict_horizon_check = False
    elif selected_specification.startswith("AT6"):
        A = selected_specification[-1]

        def getSpecification(A):
            if A == "A":
                UB = 4
                SL = 35
            elif A == "B":
                UB = 8
                SL = 50
            else:
                UB = 20
                SL = 65

            return "always[0,30](RPM < 3000) -> always[0,{0}](SPEED < {1})".format(UB, SL)

        if selected_specification.endswith("ABC"):
            specification = "{} and {} and {}".format(getSpecification("A"), getSpecification("B"),
                                                      getSpecification("C"))

            # specifications = [getSpecification("A"), getSpecification("B"), getSpecification("C")]
            specifications = [specification]
        else:
            specification = getSpecification(A)

            specifications = [specification]

        strict_horizon_check = True
    elif selected_specification.startswith("ATX1"):
        G = int(selected_specification[-1])
        # Only for G == 3 or G == 4.
        specification = "always[0,30]( (GEAR == {0}) -> (SPEED > 10*{0}) )".format(G)

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification == "ATX2":
        specification = "not(always[10,30]( (50 <= SPEED) and (SPEED <= 60) ))"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification.startswith("ATX6"):
        # This is a variant of AT6 from "Falsification of Hybrid Systems Using
        # Adaptive Probabilistic Search".
        V = int(selected_specification[-1])
        if V == 1:
            V1 = 80
            V2 = 4500
            T = 30
        else:
            V1 = 50
            V2 = 2700
            T = 30

        specification = "always[0,10](SPEED < {}) or eventually[0,{}]({} < RPM)".format(V1, T, V2)

        specifications = [specification]
        strict_horizon_check = True
    else:
        raise Exception("Unknown specification '{}'.".format(selected_specification))

    return specifications[0], strict_horizon_check


def test_at():
    spec = build_specification('AT51')
    ce, all, tester = falsify(
        sut=get_sut(),
        formula=STLRobustness(formula=spec[0], default_strict_horizon_check=spec[1], default_scale=True),
        n=300,
        exploit_generator=OGAN(
            parameters=ogan_parameters,
            model=OGAN_Model(ogan_model_parameters)
        )
    )
    pd.set_option('display.max_rows', None)
    print(all)
