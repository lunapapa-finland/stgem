from .generator import WOGAN
from .model import WOGAN_Model
from .testheuristic import WOGAN_TestHeuristic
WOGANGenerator = WOGAN
WOGANAlgorithm = WOGAN_TestHeuristic

def get_parameters(identifier, execution_budget, random_search="uniform", network_type="convolution"):
    """Returns preset WOGAN test heuristic parameters according to the given
    identifier."""
    
    if execution_budget < 1:
        raise ValueError("The execution budget must be positive.")

    match identifier.lower():
        case "default":
            random_search_proportion = 0.05
            random_search_samples = int(random_search_proportion*execution_budget)
            if random_search_samples < 1:
                raise ValueError("The execution budget is so low that initial random search has no execution budget.")

            if random_search.lower() not in ["uniform", "lhs"]:
                raise ValueError("Unsupported initial random search '{}'.".format(random_search))
            lhs_samples = int(random_search_proportion*execution_budget) + 1

            model_sampler = "RejectionSampler"
            model_sampler_parameters = {
                "objective_coef": 0.95,
                "N_candidate_tests": 1,
                "invalid_threshold": 100
            }

            generator_parameters = {
                "wgan_batch_size": 32,
                "model_sampler": model_sampler,
                "model_sampler_parameters": model_sampler_parameters,
                "training_data_sampler": "SBST_Sampler",
                "training_data_sampler_parameters": {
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

            match network_type.lower():
                case "convolution":
                    analyzer_parameters = {
                        "optimizer": "Adam",
                        "lr": 0.001,
                        "betas": [0, 0.9],
                        "loss": "MSE,logit",
                        "l2_regularization_coef": 0.01,
                        "analyzer_mlm": "AnalyzerNetwork_conv",
                        "analyzer_mlm_parameters": {
                            "feature_maps": [16,16],
                            "kernel_sizes": [[2,2], [2,2]],
                            "convolution_activation": "leaky_relu",
                            "dense_neurons": 128
                        }
                    }
                case "dense":
                    analyzer_parameters = {
                        "optimizer": "Adam",
                        "lr": 0.001,
                        "betas": [0, 0.9],
                        "loss": "MSE,logit",
                        "l2_regularization_coef": 0.01,
                        "analyzer_mlm": "AnalyzerNetwork",
                        "analyzer_mlm_parameters": {
                            "hidden_neurons": [32,32],
                            "layer_normalization": False
                        }
                    }
                case _:
                    ValueError("Unknown network type '{}'.".format(network_type))

            model_parameters = {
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
                "analyzer_parameters": analyzer_parameters,
                "generator_mlm": "GeneratorNetwork",
                "generator_mlm_parameters": {
                    "noise_dim": 10,
                    "hidden_neurons": [128, 128],
                    "hidden_activation": "relu",
                    "batch_normalization": True,
                    "layer_normalization": False
                },
                "critic_mlm": "CriticNetwork",
                "critic_mlm_parameters": {
                    "hidden_neurons": [128, 128],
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
                }
            }

            test_heuristic_parameters = {
                "random_search_proportion":     random_search_proportion,
                "random_search":                random_search.lower(),
                "lhs_samples":                  lhs_samples,
                "reset_each_training":          False,
                "train_delay":                  3,
                "generator_parameters":         generator_parameters,
                "model_parameters":             model_parameters
            }
        case _:
            raise ValueError("Unknown identifier '{}'.".format(identifier))
        
    return test_heuristic_parameters
