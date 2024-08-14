from .generator import Diffusion
from .model import Diffusion_Model
from .testheuristic import Diffusion_TestHeuristic
DiffusionGenerator = Diffusion
DiffusionAlgorithm = Diffusion_TestHeuristic

def get_parameters(identifier, execution_budget, random_search="uniform"):
    """Returns preset Diffusion test heuristic parameters according to the given
    identifier."""
    
    if execution_budget < 1:
        raise ValueError("The execution budget must be positive.")

    match identifier.lower():
        case "default" | "arch24":
            random_search_proportion = 5/150
            random_search_samples = int(random_search_proportion*execution_budget)
            if random_search_samples < 1:
                raise ValueError("The execution budget is so low that initial random search has no execution budget.")

            if random_search.lower() not in ["uniform", "lhs"]:
                raise ValueError("Unsupported initial random search '{}'.".format(random_search))
            lhs_samples = int(random_search_proportion*execution_budget) + 1

            model_sampler = "RejectionSampler"
            model_sampler_parameters = {
                "objective_coef": 0.95,
                "invalid_threshold": 100
            }

            generator_parameters = {
                "analyzer_sampling_split":    0.5,
                "sampler_id":                 "Quantile_Sampler",
                "sampler_parameters": {
                    "bins":                    10,
                    "sample_with_replacement": False,
                    "quantile_start":          0.4,
                    "quantile_end":            0.03,
                    "zero_minimum":            True
                },
                "model_sampler":              model_sampler,
                "model_sampler_parameters":   model_sampler_parameters
            }
            
            analyzer = "RandomForest"
            analyzer_parameters = {}
            
            backward_model = "UNet"
            backward_model_parameters = {
                "time_embedding_dim":  20,
                "residual_connection": True,
                "max_depth":           5
            }
            
            model_parameters = {
                "analyzer":                  analyzer,
                "analyzer_parameters":       analyzer_parameters,
                "backward_model":            backward_model,
                "backward_model_parameters": backward_model_parameters,
                "ddpm":                      "DDPM",
                "ddpm_parameters": {
                    "N_steps":  75,
                    "min_beta": 10**(-4),
                    "max_beta": 0.02
                },
                "ddpm_optimizer_parameters": {
                    "optimizer": "Adam",
                    "lr":        0.001
                },
                "train_settings": {
                    "epochs":     20,
                    "batch_size": 32
                }
            }
            
            test_heuristic_parameters = {
                "random_search_proportion": random_search_proportion,
                "random_search":            random_search.lower(),
                "lhs_samples":              lhs_samples,
                "reset_each_training":      False,
                "train_delay":              1,
                "generator_parameters":     generator_parameters,
                "model_parameters":         model_parameters
            }
        case _:
            raise ValueError("Unknown identifier '{}'.".format(identifier))
        
    return test_heuristic_parameters
