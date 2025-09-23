from stgem import config
from stgem import logging

def get_DIFFUSION_parameters(identifier, execution_budget=None, network_type="convolution"):  # pylint: disable=too-many-locals
    """Returns preset Diffusion test suite generator parameters according to
    the given identifier. Different initial random searches can be specified
    with a suffix like '_lhs'. The default initial random search is uniform
    random."""
    
    if execution_budget is not None and execution_budget < 1:
        raise ValueError("The execution budget must be positive.")

    if "_" in identifier:
        identifier, random_search = identifier.split("_")
        main_id = identifier.lower()
        random_search = random_search.lower()
    else:
        main_id = identifier.lower()
        random_search = "uniform"
    
    if random_search is not None and random_search not in ["uniform", "lhs"]:
        raise ValueError(f"Unsupported initial random search '{random_search}'.")

    match main_id:
        case "default" | "arch24":
            execution_budget = 1500 if execution_budget is None else execution_budget
            random_search_proportion = 0.05
            random_search_samples = int(random_search_proportion*execution_budget)
            if random_search_samples < 1:
                raise ValueError("The execution budget is so low that initial random search has no execution budget.")

            lhs_samples = int(random_search_proportion*execution_budget) + 1

            model_sampler = "RejectionSampler"
            model_sampler_parameters = {
                "objective_coef": 0.95,
                "invalid_threshold": 100
            }

            generator_parameters = {
                "analyzer_sampling_split":          0.5,
                "training_data_sampler":            "Quantile_Sampler",
                "training_data_sampler_parameters": {
                    "bins":                    10,
                    "sample_with_replacement": False,
                    "quantile_start":          0.4,
                    "quantile_end":            0.03,
                    "zero_minimum":            True
                },
                "model_sampler":                     model_sampler,
                "model_sampler_parameters":          model_sampler_parameters
            }
            
            analyzer = "RandomForest"
            analyzer_parameters = {}
            
            backward_model = "UNet"
            backward_model_parameters = {
                "time_embedding_dim":  20,
                "residual_connection": True,
                "max_depth":           5
            }
            
            match network_type.lower():
                case "convolution" | "dense":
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
                case _:
                    raise ValueError(f"Unknown network type '{network_type}'.")
            
            tsg_parameters = {
                "execution_budget":         execution_budget,
                "random_search_proportion": random_search_proportion,
                "random_search":            random_search.lower(),
                "lhs_samples":              lhs_samples,
                "reset_each_training":      False,
                "train_delay":              1,
                "generator_parameters":     generator_parameters,
                "model_parameters":         model_parameters
            }
        case _:
            raise ValueError(f"Unknown identifier '{identifier}'.")
        
    return tsg_parameters

def get_OGAN_parameters(identifier, execution_budget=None, network_type="convolution"):
    """Returns preset OGAN test suite generator parameters according to the given
    identifier. Different initial random searches can be specified
    with a suffix like '_lhs'. The default initial random search is uniform
    random."""

    if execution_budget is not None and execution_budget < 1:
        raise ValueError("The execution budget must be positive.")

    if "_" in identifier:
        identifier, random_search = identifier.split("_")
        main_id = identifier.lower()
        random_search = random_search.lower()
    else:
        main_id = identifier.lower()
        random_search = "uniform"
    
    if random_search is not None and random_search not in ["uniform", "lhs"]:
        raise ValueError(f"Unsupported initial random search '{random_search}'.")

    match main_id:
        case "default":
            execution_budget = 300 if execution_budget is None else execution_budget
            random_search_proportion = 0.25
            random_search_samples = int(random_search_proportion*execution_budget)
            if random_search_samples < 1:
                raise ValueError("The execution budget is so low that initial random search has no execution budget.")

            lhs_samples = int(random_search_proportion*execution_budget) + 1

            model_sampler = "RejectionSampler"
            model_sampler_parameters = {
                "objective_coef": 0.95,
                "invalid_threshold": 100
            }

            generator_parameters = {
                "model_sampler": model_sampler,
                "model_sampler_parameters": model_sampler_parameters
            }

            match network_type.lower():
                case "convolution":
                    model_parameters = {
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
                case "dense":
                    model_parameters = {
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
                case _:
                    raise ValueError(f"Unknown network type '{network_type}'.")

            tsg_parameters = {
                "execution_budget":         execution_budget,
                "random_search_proportion": random_search_proportion,
                "random_search":            random_search,
                "lhs_samples":              lhs_samples,
                "reset_each_training":      True,
                "train_delay":              1,
                "generator_parameters":     generator_parameters,
                "model_parameters":         model_parameters
            }
        case "arch23":
            if random_search != "lhs":
                raise ValueError("The initial random search is always LHS in the ARCH23 setup.")

            # Proportion of the total execution budget for the initial LHS search.
            execution_budget = 1500 if execution_budget is None else execution_budget
            random_search_proportion = 0.05
            random_search_samples = int(random_search_proportion * execution_budget)
            if random_search_samples < 1:
                raise ValueError("The execution budget is so low that initial random search has no execution budget.")

            # Probability for the 'hyperheuristic' part where OGAN test
            # generation is sometimes replaced by uniform random sampling.
            # This is chosen so that on overage 25 % of the total budget is
            # used for random sampling (this includes the initial random
            # search). When the execution budget is 1500, theta is 0.21 as in
            # the ARCH-COMP 2023 report.
            theta = round((0.25*execution_budget - random_search_samples) / (execution_budget - random_search_samples), 2)

            model_sampler = "RejectionSampler"
            model_sampler_parameters = {
                "objective_coef": 0.95,
                "invalid_threshold": 100
            }

            generator_parameters = {
                "model_sampler": model_sampler,
                "model_sampler_parameters": model_sampler_parameters
            }

            match network_type.lower():
                case "convolution":
                    model_parameters = {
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
                case "dense":
                    model_parameters = {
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
                case _:
                    raise ValueError(f"Unknown network type '{network_type}'.")

            tsg_parameters = {
                "execution_budget":               execution_budget,
                "random_search_proportion":       0.05,
                "random_search":                  "lhs",
                "lhs_samples":                    75,
                "random_exploration_probability": theta,
                "exploration_warm_up":            30,
                "reset_each_training":            True,
                "train_delay":                    1,
                "generator_parameters":           generator_parameters,
                "model_parameters":               model_parameters
            }
        case _:
            raise ValueError(f"Unknown identifier '{identifier}'.")
    
    # small is the same as default, but we adjust one parameter for faster execution.
    if __debug__ and config.faster_parameters:
        tsg_parameters["model_parameters"]["noise_batch_size"] = 512

    return tsg_parameters

def get_WOGAN_parameters(identifier, execution_budget=None, network_type="convolution"):
    """Returns preset WOGAN test suite generator parameters according to the
    given identifier. Different initial random searches can be specified with a
    suffix like '_lhs'. The default initial random search is uniform random."""
    
    if execution_budget is not None and execution_budget < 1:
        raise ValueError("The execution budget must be positive.")

    if "_" in identifier:
        identifier, random_search = identifier.split("_")
        main_id = identifier.lower()
        random_search = random_search.lower()
    else:
        main_id = identifier.lower()
        random_search = "uniform"
    
    if random_search is not None and random_search not in ["uniform", "lhs"]:
        raise ValueError(f"Unsupported initial random search '{random_search}'.")

    match main_id:
        case "default":
            execution_budget = 1500 if execution_budget is None else execution_budget
            random_search_proportion = 0.05
            random_search_samples = int(random_search_proportion*execution_budget)
            if random_search_samples < 1:
                raise ValueError("The execution budget is so low that initial random search has no execution budget.")

            lhs_samples = int(random_search_proportion*execution_budget) + 1

            model_sampler = "RejectionSampler"
            model_sampler_parameters = {
                "objective_coef": 0.95,
                "invalid_threshold": 100
            }

            generator_parameters = {
                "wgan_batch_size": 32,
                "model_sampler": model_sampler,
                "model_sampler_parameters": model_sampler_parameters,
                "training_data_sampler": "Quantile_Sampler",
                "training_data_sampler_parameters": {
                    "bins": 10,
                    "sample_with_replacement": False,
                    "omit_initial_empty": False,
                    "quantile_start": 0.5,
                    "quantile_end": 0.1,
                    "zero_minimum": True
                }
            }

            match network_type.lower():
                case "convolution":
                    analyzer_parameters = {
                        "optimizer": "Adam",
                        "lr": 0.0001,
                        "betas": [0, 0.9],
                        "loss": "MSE,logit",
                        "l2_regularization_coef": 0.0,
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
                        "lr": 0.0001,
                        "betas": [0, 0.9],
                        "loss": "MSE,logit",
                        "l2_regularization_coef": 0.01,
                        "analyzer_mlm": "AnalyzerNetwork",
                        "analyzer_mlm_parameters": {
                            "hidden_neurons": [128,128],
                            "hidden_activation": "leaky_relu",
                            "batch_normalization": True,
                            "layer_normalization": False
                        }
                    }
                case _:
                    raise ValueError(f"Unknown network type '{network_type}'.")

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
                    "hidden_activation": "leaky_relu",
                    "batch_normalization": True,
                    "layer_normalization": False
                },
                "critic_mlm": "CriticNetwork",
                "critic_mlm_parameters": {
                    "hidden_neurons": [128, 128],
                    "hidden_activation": "leaky_relu",
                },
                "train_settings_init": {
                    "epochs": 2,
                    "analyzer_epochs": 10,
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

            tsg_parameters = {
                "execution_budget":          execution_budget,
                "random_search_proportion":  random_search_proportion,
                "random_search":             random_search,
                "lhs_samples":               lhs_samples,
                "reset_each_training":       False,
                "train_delay":               3,
                "generator_parameters":      generator_parameters,
                "model_parameters":          model_parameters
            }
        case "test":
            execution_budget = 1500 if execution_budget is None else execution_budget
            random_search_proportion = 0.05
            random_search_samples = int(random_search_proportion*execution_budget)
            if random_search_samples < 1:
                raise ValueError("The execution budget is so low that initial random search has no execution budget.")

            lhs_samples = int(random_search_proportion*execution_budget) + 1

            model_sampler = "RejectionSampler"
            model_sampler_parameters = {
                "objective_coef": 0.95,
                "invalid_threshold": 100
            }

            generator_parameters = {
                "wgan_batch_size": 32,
                "model_sampler": model_sampler,
                "model_sampler_parameters": model_sampler_parameters,
                "training_data_sampler": "Quantile_Sampler",
                "training_data_sampler_parameters": {
                    "bins": 10,
                    "sample_with_replacement": False,
                    "omit_initial_empty": False,
                    "quantile_start": 0.5,
                    "quantile_end": 0.025,
                    "zero_minimum": True
                }
            }

            match network_type.lower():
                case "convolution":
                    analyzer_parameters = {
                        "optimizer": "Adam",
                        "lr": 0.0001,
                        "betas": [0, 0.9],
                        "loss": "MSE,logit",
                        "l2_regularization_coef": 0.0,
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
                        "lr": 0.0001,
                        "betas": [0, 0.9],
                        "loss": "MSE,logit",
                        "l2_regularization_coef": 0.01,
                        "analyzer_mlm": "AnalyzerNetwork",
                        "analyzer_mlm_parameters": {
                            "hidden_neurons": [128,128],
                            "hidden_activation": "leaky_relu",
                            "batch_normalization": True,
                            "layer_normalization": False
                        }
                    }
                case _:
                    raise ValueError(f"Unknown network type '{network_type}'.")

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
                    "hidden_activation": "leaky_relu",
                    "batch_normalization": True,
                    "layer_normalization": False
                },
                "critic_mlm": "CriticNetwork",
                "critic_mlm_parameters": {
                    "hidden_neurons": [128, 128],
                    "hidden_activation": "leaky_relu",
                },
                "train_settings_init": {
                    "epochs": 2,
                    "analyzer_epochs": 10,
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

            tsg_parameters = {
                "execution_budget":          execution_budget,
                "random_search_proportion":  random_search_proportion,
                "random_search":             random_search,
                "lhs_samples":               lhs_samples,
                "reset_each_training":       False,
                "train_delay":               3,
                "generator_parameters":      generator_parameters,
                "model_parameters":          model_parameters
            }

        case _:
            raise ValueError(f"Unknown identifier '{identifier}'.")
        
    return tsg_parameters


def get_LLM_parameters(identifier, execution_budget=None):
    """Returns preset LLM test suite generator parameters according to the given
    identifier. Different initial random searches can be specified
    with a suffix like '_lhs'. The default initial random search is uniform
    random.
    
    Available identifiers:
    - 'default': OpenAI GPT-4 configuration (requires OPENAI_API_KEY)
    - 'anthropic': Anthropic Claude configuration (requires ANTHROPIC_API_KEY)  
    - 'local': Local LLM configuration (e.g., Ollama at localhost:11434)
    - 'mock': Mock LLM for testing (no API calls)
    
    Environment variables:
    - OPENAI_API_KEY: API key for OpenAI models
    - ANTHROPIC_API_KEY: API key for Anthropic models  
    - LLM_TEMPERATURE: Override temperature (0.0-2.0)
    - LLM_MAX_TOKENS: Override max tokens
    - LLM_MODEL_NAME: Override model name
    
    Examples:
        # Basic usage
        params = get_LLM_parameters("default", execution_budget=200)
        
        # Use Anthropic Claude
        params = get_LLM_parameters("anthropic")
        
        # Mock for testing  
        params = get_LLM_parameters("mock", execution_budget=50)
    """
    import os  # Import here to avoid global import

    if execution_budget is not None and execution_budget < 1:
        raise ValueError("The execution budget must be positive.")

    if "_" in identifier:
        identifier, random_search = identifier.split("_")
        main_id = identifier.lower()
        random_search = random_search.lower()
    else:
        main_id = identifier.lower()
        random_search = "uniform"
    
    if random_search is not None and random_search not in ["uniform", "lhs"]:
        raise ValueError(f"Unsupported initial random search '{random_search}'.")

    match main_id:
        case "openai":
            execution_budget = 300 if execution_budget is None else execution_budget
            random_search_proportion = 0.1
            lhs_samples = int(random_search_proportion*execution_budget) + 1

            generator_parameters = {
                # REQUIRED: which variant to run
                "generator_mode": "llm_as_a_generator",  # or "llm_as_a_hyperheuristic_policy_updater"

                # Common across both variants
                "json_contract": {
                    "candidate_schema":      {"name": "stgem.candidate",      "version": "1.0.0"},
                    "policy_schema":         {"name": "stgem.policy",         "version": "1.0.0"},
                    "policy_update_schema":  {"name": "stgem.policy_update",  "version": "1.0.0"},
                    "allow_minor": True  # accept minor/patch response versions; model will validate
                },

                "discipline_defaults": {
                    "enforce_bounds": True,
                    "rounding": 3,               # decimals; None to disable
                    "no_duplicates": True,
                    "no_repeat_tol": 1e-6,       # normalized-space epsilon for duplicate detection
                    "snap_grid": None,           # e.g., 0.01 to snap continuous dims to a grid
                    "rate_limit": {              # for piecewise signals (applied after flattening)
                    "enabled": False,          # True to enforce |x[i] - x[i-1]| <= delta_max
                    "delta_max": 0.1
                    },
                    "monotone": None             # "nondecreasing" | "nonincreasing" | None
                },

                "history_window": {
                    # For policy training (comprehensive analysis)
                    "train_k_best": 15,          # Show more best results for strategy development
                    "train_last_n": 25,          # Show more recent context for trend analysis
                    # For candidate generation (focused guidance)  
                    "candidate_k_best": 5,       # Show top performers for inspiration
                    "candidate_last_n": 10,      # Show recent attempts to avoid repetition
                    # Legacy support
                    "k_best": 10,
                    "last_n": 20
                },

                "fallback": {
                    "max_parse_retries": 2,      # retries on non-JSON responses
                    "on_fail": "uniform",        # "uniform" | "midpoint"
                },

                # Variant-specific section (only used if mode == "llm_as_a_hyperheuristic_policy_updater")
                "sampler": {
                    "enabled": True,             # ignored in generator mode 1; required in mode 2
                    "sampler_type": "operator_mixture",  # "operator_mixture" | "gaussian_mixture" | "lhs"
                    "batch_size": 1,             # candidates per step (TSG still executes 1; batch useful for local selection)
                    "temperature": 1.0,          # optional softmax temp over operators
                    "cov_scale": 0.1,            # if gaussian-based
                    "restart_probability": 0.0,  # occasional global restart
                    "operator_defaults": [
                    # Enhanced defaults with temporal-aware operators for CPS/STL
                    {"id":"seg_shift", "weight":0.1, "params":{"scope":"all","mag":[-0.2,0.2]}},
                    {"id":"temporal_focus","weight":0.25, "params":{"target_segments":[0,1],"intensity":1.8,"focus_type":"increase"}},
                    {"id":"boundary_probe","weight":0.2, "params":{"boundary_type":"upper","margin":0.02,"pattern":"early_segments"}},
                    {"id":"temporal_pattern","weight":0.15, "params":{"pattern":"spike_early","intensity":0.9}},
                    {"id":"stl_violation_focus","weight":0.25, "params":{"formula_type":"always_less_than","critical_value":20,"strategy":"boundary_cross","violation_segments":2}},
                    {"id":"segment_correlation","weight":0.05, "params":{"correlation":"smooth","strength":0.6}}
                    ]
                }
            }


            model_parameters = {
                # Provider / model selection
                "provider": "openai",                      # e.g., "openai" | "groq" | "ollama" | "azure_openai"
                "model_name": os.getenv("LLM_MODEL_NAME", "gpt-4"),
                "api_key":   os.getenv("OPENAI_API_KEY"),

                # Inference knobs
                "context_window": 4000,
                "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "500")),
                "temperature": float(os.getenv("LLM_TEMPERATURE", "0.7")),
                "top_p": 1.0,

                # Client behavior
                "client_kwargs": {
                    "timeout": 30,
                    "max_retries": 3,
                    "trace_enabled": True,
                    "trace_dir": "tests/runs/{run_id}/trace/{policy_id}"  # Model will format run_id and policy_id
                },

                # History Compression (Model-owned)
                "history_compression": {
                    "enabled": True,
                    "k_best": 10,
                    "last_n": 20
                },

                # JSON-only contract strictness (the Model enforces)
                "strict_json": True,
                "retry_on_schema_mismatch": 1,     # extra retry with “JSON only, schema=<x>, version=<y>”
                "allow_minor_versions": True,      # accept 1.x when we ask for 1.0.0

                # Prompt assembly knobs (the Model uses these to build consistent headers)
                "prompt": {
                    "system_prefix": "You are an expert test-input planner...",
                    "include_contract_header": True, # include {"contract":{"schema":"...","version":"..."}} in every user prompt
                    "include_sut_summary": True,     # SUT name, input bounds, objective
                    "include_budget_slice": True,    # total, slice idx/budget if you add slices later
                    "include_discipline": True,
                    "include_history": True,
                    "history_compaction": {"k_best": 10, "last_n": 20}
                },

                # Versioned schemas the Model expects (duplicated here for clarity)
                "schemas": {
                    "candidate":     {"name": "stgem.candidate",     "version": "1.0.0"},
                    "policy":        {"name": "stgem.policy",        "version": "1.0.0"},
                    "policy_update": {"name": "stgem.policy_update", "version": "1.0.0"}
                },

                # Policy revisioning (Model-owned)
                "policy_revisioning": {
                    "snapshot_enabled": True,
                    "snapshot_dir": "tests/runs/{run_id}/policy/{policy_id}",  # Model will format
                    "max_history_records": 1000
                }
            }


            tsg_parameters = {
            "execution_budget":         execution_budget,
            "random_search_proportion": random_search_proportion,
            "random_search":            random_search,          # "uniform" | "lhs"
            "lhs_samples":              lhs_samples,
            "reset_each_training":      False,
            "train_delay":              1,                     # kept for compatibility; TSG won’t use it to trigger LLM policy
            "generator_parameters":     generator_parameters,
            "model_parameters":         model_parameters,
            "policy_update_frequency":  max(100, int((1-random_search_proportion)*execution_budget/5))
            }

        case "mock":
            # Configuration for testing/development with mock LLM
            execution_budget = 50 if execution_budget is None else execution_budget
            random_search_proportion = 0.1
            lhs_samples = int(random_search_proportion*execution_budget) + 1

            generator_parameters = {
                # REQUIRED: which variant to run
                "generator_mode": "llm_as_a_generator",  # "llm_as_a_generator" or "llm_as_a_hyperheuristic_policy_updater"

                # Common across both variants
                "json_contract": {
                    "candidate_schema":      {"name": "stgem.candidate",      "version": "1.0.0"},
                    "policy_schema":         {"name": "stgem.policy",         "version": "1.0.0"},
                    "policy_update_schema":  {"name": "stgem.policy_update",  "version": "1.0.0"},
                    "allow_minor": True  # accept minor/patch response versions; model will validate
                },

                "discipline_defaults": {
                    "enforce_bounds": True,
                    "rounding": 3,               # decimals; None to disable
                    "no_duplicates": True,
                    "no_repeat_tol": 1e-6,       # normalized-space epsilon for duplicate detection
                    "snap_grid": None,           # e.g., 0.01 to snap continuous dims to a grid
                    "rate_limit": {              # for piecewise signals (applied after flattening)
                    "enabled": False,          # True to enforce |x[i] - x[i-1]| <= delta_max
                    "delta_max": 0.1
                    },
                    "monotone": None             # "nondecreasing" | "nonincreasing" | None
                },

                "history_window": {
                    # For policy training (comprehensive analysis)
                    "train_k_best": 15,          # Show more best results for strategy development
                    "train_last_n": 25,          # Show more recent context for trend analysis
                    # For candidate generation (focused guidance)  
                    "candidate_k_best": 5,       # Show top performers for inspiration
                    "candidate_last_n": 10,      # Show recent attempts to avoid repetition
                    # Legacy support
                    "k_best": 10,
                    "last_n": 20
                },

                "fallback": {
                    "max_parse_retries": 2,      # retries on non-JSON responses
                    "on_fail": "uniform",        # "uniform" | "midpoint"
                },

                # Variant-specific section (only used if mode == "llm_as_a_hyperheuristic_policy_updater")
                "sampler": {
                    "enabled": True,             # ignored in generator mode 1; required in mode 2
                    "sampler_type": "operator_mixture",  # "operator_mixture" | "gaussian_mixture" | "lhs"
                    "batch_size": 1,             # candidates per step (TSG still executes 1; batch useful for local selection)
                    "temperature": 1.0,          # optional softmax temp over operators
                    "cov_scale": 0.1,            # if gaussian-based
                    "restart_probability": 0.0,  # occasional global restart
                    "operator_defaults": [
                    # Enhanced defaults with temporal-aware operators for CPS/STL
                    {"id":"seg_shift", "weight":0.1, "params":{"scope":"all","mag":[-0.2,0.2]}},
                    {"id":"temporal_focus","weight":0.25, "params":{"target_segments":[0,1],"intensity":1.8,"focus_type":"increase"}},
                    {"id":"boundary_probe","weight":0.2, "params":{"boundary_type":"upper","margin":0.02,"pattern":"early_segments"}},
                    {"id":"temporal_pattern","weight":0.15, "params":{"pattern":"spike_early","intensity":0.9}},
                    {"id":"stl_violation_focus","weight":0.25, "params":{"formula_type":"always_less_than","critical_value":20,"strategy":"boundary_cross","violation_segments":2}},
                    {"id":"segment_correlation","weight":0.05, "params":{"correlation":"smooth","strength":0.6}}
                    ]
                }
            }

            model_parameters = {
                # Provider / model selection
                "provider": "mock",                     
                "model_name": os.getenv("LLM_MODEL_NAME", "gpt-4"),
                "api_key":   os.getenv("OPENAI_API_KEY"),

                # Inference knobs
                "context_window": 4000,
                "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "500")),
                "temperature": float(os.getenv("LLM_TEMPERATURE", "0.7")),
                "top_p": 1.0,

                # Client behavior
                "client_kwargs": {
                    "timeout": 30,
                    "max_retries": 3,
                    "trace_enabled": True,
                    "trace_dir": "tests/runs/{run_id}/trace/{policy_id}"  # Model will format run_id and policy_id
                },

                # JSON-only contract strictness (the Model enforces)
                "strict_json": True,
                "retry_on_schema_mismatch": 1,     # extra retry with “JSON only, schema=<x>, version=<y>”
                "allow_minor_versions": True,      # accept 1.x when we ask for 1.0.0

                # Prompt assembly knobs (the Model uses these to build consistent headers)
                "prompt": {
                    "system_prefix": "You are an expert test-input planner...",
                    "include_contract_header": True, # include {"contract":{"schema":"...","version":"..."}} in every user prompt
                    "include_sut_summary": True,     # SUT name, input bounds, objective
                    "include_budget_slice": True,    # total, slice idx/budget if you add slices later
                    "include_discipline": True,
                    "include_history": True,
                    "history_compaction": {"k_best": 10, "last_n": 20}
                },

                # Versioned schemas the Model expects (duplicated here for clarity)
                "schemas": {
                    "candidate":     {"name": "stgem.candidate",     "version": "1.0.0"},
                    "policy":        {"name": "stgem.policy",        "version": "1.0.0"},
                    "policy_update": {"name": "stgem.policy_update", "version": "1.0.0"}
                },

                # Policy revisioning (Model-owned)
                "policy_revisioning": {
                    "snapshot_enabled": True,
                    "snapshot_dir": "tests/runs/{run_id}/policy/{policy_id}",  # Model will format
                    "max_history_records": 1000
                }
            }

            tsg_parameters = {
            "execution_budget":         execution_budget,
            "random_search_proportion": random_search_proportion,
            "random_search":            random_search,          # "uniform" | "lhs"
            "lhs_samples":              lhs_samples,
            "reset_each_training":      False,
            "train_delay":              1,                     # kept for compatibility; TSG won’t use it to trigger LLM policy
            "generator_parameters":     generator_parameters,
            "model_parameters":         model_parameters,
            "policy_update_frequency":  max(100, int((1-random_search_proportion)*execution_budget/5))
            }

  
    return tsg_parameters
