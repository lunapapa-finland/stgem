ogan_parameters = {
    "signal": {
        "fitness_coef": 0.95,
        "train_delay": 1,
        "N_candidate_tests": 1,
        "reset_each_training": True
    },
    "nonsignal": {
        "fitness_coef": 0.95,
        "train_delay": 1,
        "N_candidate_tests": 1,
        "reset_each_training": True
        # "invalid_threshold": 100, # Q: Current Setup in OGAN Code
        # "reset_each_training": False # Q: Current Setup in OGAN Code
    }
}


ogan_model_parameters = {
    "signal": {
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
                # Only in cc model
                # "convolution_activation": "relu",
                "convolution_activation": "leaky_relu",
                "dense_neurons": 128
            },
            "train_settings_init": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32},
            # Only in sc model
            # "train_settings_init": {"epochs": 2, "discriminator_epochs": 15, "generator_batch_size": 32},
            "train_settings": {"epochs": 1, "discriminator_epochs": 15, "generator_batch_size": 32}
        }
    },
    "nonsignal": {
        "dense": {
            "optimizer": "Adam",
            "discriminator_lr": 0.001,
            "discriminator_betas": [0.9, 0.999],
            "generator_lr": 0.0001,
            "generator_betas": [0.9, 0.999],
            # "noise_batch_size": 512, # Q: Current Setup in OGAN Code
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
}