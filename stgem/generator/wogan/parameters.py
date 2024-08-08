wogan_parameters = {
    "signal": {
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
    },
    "nonsignal": {
        "wgan_batch_size": 32,
        "fitness_coef": 0.95,
        "train_delay": 3,
        "N_candidate_tests": 1,
        # "invalid_threshold": 100, # Q: Current Setup in WOGAN Code
        "sampler_id": "SBST_Sampler",
        "sampler_parameters": {
            "shift_function": "linear",
            "bins": 10,
            "sampling_bins": 10,
            "sample_with_replacement": False,  # No such Setup in WOGAN but in all Sampler, it is ok
            "omit_initial_empty": False,  # Overwrites the default setup in Samplers (original setup is True for all Sampler classes)
            "quantile_start": 1/3,  # Overwrites the default setup in Samplers (original setup is 0.5 for all Sampler classes)
            "quantile_end": 1/3,  # Overwrites the default setup in Samplers (original setup is 0.1 for all Sampler classes)
            "zero_minimum": True,  # No such Setup in WOGAN but in all Sampler, it is ok
            "shift_function": "linear",  # Only SBST and Quantile need this and they are default setup in the Sampler Code
            "shift_function_parameters": {"initial": 0, "final": 3}  # Only SBST and Quantile need this and they are default setup in the Sampler Code
        }
    }
}

analyzer_mlm_parameters = {
    "signal": {
        "convolution": {
            "feature_maps": [16, 16],
            "kernel_sizes": [[2, 2], [2, 2]],
            "convolution_activation": "leaky_relu",
            "dense_neurons": 128
        }
    },
    "nonsignal": {
        "dense": {
            "hidden_neurons": [128, 128, 128],
            # "hidden_neurons": [32, 32], # Current Setup in WOGAN Code
            "layer_normalization": False
        }
    }
}


wogan_model_parameters = {
    "signal": { 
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
            "analyzer_mlm_parameters": analyzer_mlm_parameters["signal"]["convolution"]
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
    },
    "nonsignal": {
        "critic_optimizer": "Adam",
        #"critic_lr": 0.00005, # Current Setup in WOGAN Code
        "critic_lr": 0.0001,
        "critic_betas": [0, 0.9],
        "generator_optimizer": "Adam",
        #"generator_lr": 0.00005,  # Current Setup in WOGAN Code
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
            "analyzer_mlm": "AnalyzerNetwork",
            ## Refer to analyzer_mlm_parameters dict in this module
            "analyzer_mlm_parameters": analyzer_mlm_parameters["nonsignal"]["dense"]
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
}


