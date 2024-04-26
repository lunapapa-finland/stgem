from stgem.features import FeatureVector, Signal
from stgem.generator.ogan.generator import OGAN
from stgem.generator.ogan.model import OGAN_Model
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
            "hidden_neurons": [128,128,128],
            "hidden_activation": "leaky_relu"
        },
        "discriminator_mlm": "DiscriminatorNetwork1dConv",
        "discriminator_mlm_parameters": {
            "feature_maps": [16, 16],
            "kernel_sizes": [[2,2], [2,2]],
            "convolution_activation": "relu",
            "convolution_activation": "leaky_relu",
            "dense_neurons": 128
        },
        "train_settings_init": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32},
        "train_settings": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32}
    }
}

wogan_parameters = {
    "wgan_batch_size": 32,
    "fitness_coef": 0.95,
    "train_delay": 3,
    "N_candidate_tests": 1,
    "sampler_id": "SBST_Sampler",
    "sampler_parameters": {
        "shift_function": "linear",
        "bins": 10,
        "sampling_bins": 10,
        "sample_with_replacement": False,
        "omit_initial_empty": False,
        "quantile_start": 1/3,
        "quantile_end": 1/3,
        "zero_minimum": True,
        "shift_function_parameters": {"initial": 0, "final": 3}
    }
}

analyzer_mlm_parameters = {
    "convolution": {
        "feature_maps": [16,16],
        "kernel_sizes": [[2,2], [2,2]],
        "convolution_activation": "leaky_relu",
        "dense_neurons": 128
    }
}

wogan_model_parameters = {
    "critic_optimizer": "Adam",
    "critic_lr": 0.0001,
    "critic_betas": [0, 0.9],
    "generator_optimizer": "Adam",
    "generator_lr": 0.0001,
    "generator_betas": [0, 0.9],
    "noise_batch_size": 32,
    "gp_coefficient": 10,
    "eps": 1e-6,
    "report_wd": True,
    "analyzer": "Analyzer_NN",
    "analyzer_parameters": {
        "optimizer": "Adam",
        "lr": 0.001,
        "betas": [0, 0.9],
        "loss": "MSE,logit",
        "l2_regularization_coef": 0.01,
        "analyzer_mlm": "AnalyzerNetwork_conv",
        "analyzer_mlm_parameters": analyzer_mlm_parameters["convolution"]
    },
    "generator_mlm": "GeneratorNetwork",
    "generator_mlm_parameters": {
        "noise_dim": 10,
        "hidden_neurons": [128,128],
        "hidden_activation": "relu",
        "batch_normalization": True,
        "layer_normalization": False
    },
    "critic_mlm": "CriticNetwork",
    "critic_mlm_parameters": {
        "hidden_neurons": [128,128],
        "hidden_activation": "leaky_relu",
    },
    "train_settings_init": {
        "epochs": 3,
        "analyzer_epochs": 20,
        "critic_steps": 5,
        "generator_steps": 1
    },
    "train_settings": {
        "epochs": 2,
        "analyzer_epochs": 10,
        "critic_steps": 5,
        "generator_steps": 1
    },
}

def get_sut(mode=None):
    # This range is determined by the minimum and maximum over a 1000
    # random executions.
    ref_input_range = [[-250, 0], [-240, 10], [-230, 20], [-220, 30], [-210, 40]]

    # Notice that the output_range is changed in some specifications.
    sut_parameters = {"type": "simulink",
                      "model_file": "models/cc/cars",
                      "input_type": "piecewise constant signal",
                      "output_type": "signal",
                      "inputs": ["THROTTLE", "BRAKE"],
                      "outputs": ["Y1", "Y2", "Y3", "Y4", "Y5"],
                      "input_range": [[0, 1], [0, 1]],
                      "output_range": ref_input_range,
                      "simulation_time": 100,
                      "time_slices": [5, 5],
                      "sampling_step": 0.01,
                     }

    sim_time = 100
    time_slices = [5, 5]

    output_names = ["Y1", "Y2", "Y3", "Y4", "Y5"]
    output_features = []
    for idx in range(len(output_names)):
        name = output_names[idx]
        ranges = ref_input_range[idx]
        output_features.append(
            Signal(name, min_value=ranges[0], max_value=ranges[1])
        )

    sut = Matlab(
        'models/cc/cars',
        sim_time,
        FeatureVector(
            'inputs',
            features=[
                Signal(
                    'THROTTLE',
                    min_value=0, max_value=1,
                    N_control_points=int(sim_time / time_slices[0]),
                    sampling_period=0.01,
                    synthesization_method='piecewise constant',
                    duration=sim_time
                ),
                Signal(
                    'BRAKE',
                    min_value=0, max_value=1,
                    N_control_points=int(sim_time / time_slices[1]),
                    sampling_period=0.01,
                    synthesization_method='piecewise constant',
                    duration=sim_time
                )
            ]
        ),
        FeatureVector('outputs', features=output_features)
    )
    sut.setup()
    return sut

def build_specification(selected_specification):
    # Some ARCH-COMP specifications have requirements whose horizon is longer
    # than the output signal for some reason. Thus strict horizon check needs
    # to be disabled in some cases.
    if selected_specification == "CC1":
        specification = "always[0,100]( Y5 - Y4 <= 40 )"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification == "CC2":
        specification = "always[0,70]( eventually[0,30]( Y5 - Y4 >= 15 ) )"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification == "CC3":
        specification = "always[0,80]( (always[0,20]( Y2 - Y1 <= 20 )) or (eventually[0,20]( Y5 - Y4 >= 40 )) )"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification == "CC4":
        specification = "always[0,65]( eventually[0,30]( always[0,20]( Y5 - Y4 >= 8 ) ) )"

        specifications = [specification]
        strict_horizon_check = False
    elif selected_specification == "CC5":
        specification = "always[0,72]( eventually[0,8]( always[0,5]( Y2 - Y1 >= 9 ) implies always[5,20]( Y5 - Y4 >= 9 ) ) )"

        specifications = [specification]
        strict_horizon_check = True
    elif selected_specification == "CCX":
        def getSpecification(N):
            return "always[0, 50](Y{} - Y{} > 7.5)".format(N+1, N)

        F1 = getSpecification(1)
        F2 = getSpecification(2)
        F3 = getSpecification(3)
        F4 = getSpecification(4)
        specification = "{} and {} and {} and {}".format(F1, F2, F3, F4)

        #specifications = [specification]
        specifications = [F1, F2, F3, F4]
        strict_horizon_check = True
    else:
        raise Exception("Unknown specification '{}'.".format(selected_specification))

    return specifications[0]


def test_cc():
    falsify(
        sut=get_sut(),
        formula=build_specification('CC3'),
        n=100,
        exploit_generator=OGAN(
            parameters=ogan_parameters,
            model=OGAN_Model(ogan_model_parameters)
            )
        )