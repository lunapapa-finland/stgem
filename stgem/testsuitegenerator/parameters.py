from stgem import config
from stgem import logging
import os
import math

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
    """Return preset LLM-based generator parameters.

    Supported identifier formats:
        * default_<token>_<RandomSearchMethod> → mock LLM with arm token combination, RandomSearchMethod must be uniform.
        * openai_<model>_<effort>_<token>_<RandomSearchMethod> → Real(openai) LLM with arm token combination, RandomSearchMethod must be uniform.

    Tokens map to arms as follows:
        rsl: Random + Lineage + Semantics
        r:   Random only
        s:   Semantics only
        l:   Lineage only
        rs:  Random + Semantics
        rl:  Random + Lineage
        sl:  Semantics + Lineage

    A ValueError is raised if the identifier deviates from these patterns.
    """

    if execution_budget is None:
        execution_budget = 1000 # Default budget
    elif execution_budget is not None and execution_budget < 1:
        raise ValueError("The execution budget must be positive.")

    # Parse identifier and collect arm token/random-search settings.
    allowed_tokens = {"rsl", "s", "l", "r", "rs", "rl", "sl"}
    allowed_tokens_display = ", ".join(sorted(allowed_tokens))
    model_info: list[str] | None = None
    random_search = None
    arm_token = None

    ident_lower = identifier.lower()
    if ident_lower.startswith("default_"):
        parts = identifier.split("_")
        if len(parts) != 3:
            raise ValueError(
                "Expected identifier 'default_<token>_<RandomSearchMethod>' with exactly three segments."
            )
        _, token, search_method = parts
        token_lower = token.lower()
        search_lower = search_method.lower()
        if token_lower not in allowed_tokens:
            raise ValueError(
                f"Unknown EXP3 arm token '{token}'. Allowed tokens: {allowed_tokens_display}."
            )
        if search_lower != "uniform":
            raise ValueError(
                "Only 'uniform' is supported for RandomSearchMethod in default identifiers."
            )
        arm_token = token_lower
        random_search = search_lower
    elif ident_lower.startswith("openai_"):
        parts = identifier.split("_")
        if len(parts) != 5:
            raise ValueError(
                "Expected identifier 'openai_<model>_<effort>_<token>_uniform' with exactly five segments."
            )
        _, model, effort, token, search_method = parts
        token_lower = token.lower()
        search_lower = search_method.lower()
        if token_lower not in allowed_tokens:
            raise ValueError(
                f"Unknown EXP3 arm token '{token}'. Allowed tokens: {allowed_tokens_display}."
            )
        if search_lower != "uniform":
            raise ValueError("Only 'uniform' is supported as the random-search method.")
        model_info = ["openai", model, effort]
        arm_token = token_lower
        random_search = search_lower
    else:
        raise ValueError("identifier is in wrong format.")
    

    # --- Generator parameters (local sampler knobs) ---
    generator_parameters = {
        # LLM generation mode (only "generating" is supported).
        "llm_generation_configuration": {
            "mode": "generating",
        },
        # Duplicate filter: numeric closeness guard triggered on stagnation/escape.
        "duplicate_filter": {
            "atol": 1e-4,
            "rtol": 1e-6,
            "patience": 6,
        },
        # Escape policy: weights and heuristics that steer lineage exploration.
        "escape_policy": {
            "escape_rank_weight": 1.0,
            "escape_descendant_weight": 0.2,
            "escape_recency_weight": 0.0,
            "escape_random_bonus": -2.0,
            "escape_random_tolerance": 0.01,
            "escape_similarity_threshold": 0.02,
            "escape_similarity_penalty": 1.0,
            "escape_best_distance_weight": -0.5,
            "escape_no_improve_weight": 0.05,
            "escape_retry_penalty": 1.0,
            "escape_random_override": True,
        },
    }

    # --- Client parameters (LLM API communication & logging) ---
    client_parameters = {
        # Client/API: which backend to use (e.g., 'default' mock or 'openai')
        "model_type": "default",
        # Client/API: API key (used when a real API is enabled)
        "api_key": "Mockkey",  # Default mock key
        # Client/API: model name or identifier
        "model": "MockModel",  # Default mock model
        # Client/API: LLM sampling temperature (NOT the generator sampler temperature)
        "llm_temperature": 0.1,
        # Client/API: token and sampling controls
        "max_output_tokens": 500000,
        "top_p": 0.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "generating_reasoning": {
            "effort": "low"
        },
        "base_url" : None,  # For custom endpoints (e.g., Azure)
        # Logging: base directory for per-run logs (a UUID subdir is created by default)
        "log_base_dir": "./runs",
        # Logging: interactions log filename (inside the run_id directory by default)
        "interaction_log_filename": "llm_interactions.jsonl",
        # Logging: organize logs under <log_base_dir>/<run_id>/ by default
        "use_uuid_subdir": True,
        # Logging: supply a fixed run_id (UUID string) or leave None to auto-generate
        "run_id": None,
    }

    # --- Prompt parameters (prompt building & constraint summaries) ---
    prompt_parameters = {
        # Prompt: path to YAML template with header/body for different prompt types
        "yaml_path": "./stgem/testgenerator/llm/config/prompt_builder.yaml",
        # Prompt: cap the number of words the model may use in the 'reason' field per candidate
        "reason_words_limit": 20,
        "history_hidden_threshold": None,  # Or None, so that all history is visible.
        "no_of_candidates": 1, # Number of candidates to request from the LLM per generation call.
    }

    
    if model_info and model_info[0] == "openai":
        client_parameters.update({
            "model_type": model_info[0],
            # Do NOT hardcode secrets; rely on env var OPENAI_API_KEY
            "api_key": os.getenv("OPENAI_API_KEY"),
            "model": model_info[1],
            "use_response_format_json": True,
            "generating_reasoning": {
                "effort": model_info[2]
            },
        })
    else:
        pass
    allowed_arm_sets = {
        "rsl": {
            "RandomGenerator": True,
            "LLM_as_Generator_Lineage": True,
            "LLM_as_Generator_Semantics": True,
        },
        "r": {
            "RandomGenerator": True,
            "LLM_as_Generator_Lineage": False,
            "LLM_as_Generator_Semantics": False,
        },
        "s": {
            "RandomGenerator": False,
            "LLM_as_Generator_Lineage": False,
            "LLM_as_Generator_Semantics": True,
        },
        "l": {
            "RandomGenerator": False,
            "LLM_as_Generator_Lineage": True,
            "LLM_as_Generator_Semantics": False,
        },
        "rs": {
            "RandomGenerator": True,
            "LLM_as_Generator_Lineage": False,
            "LLM_as_Generator_Semantics": True,
        },
        "rl": {
            "RandomGenerator": True,
            "LLM_as_Generator_Lineage": True,
            "LLM_as_Generator_Semantics": False,
        },
        "sl": {
            "RandomGenerator": False,
            "LLM_as_Generator_Lineage": True,
            "LLM_as_Generator_Semantics": True,
        },
    }

    if arm_token not in allowed_arm_sets:
        allowed_list = ", ".join(sorted(allowed_arm_sets))
        raise ValueError(
            f"Unknown EXP3 arm token '{arm_token}'. Allowed values: {allowed_list}."
        )

    arm_enabled = allowed_arm_sets[arm_token].copy()

    exp3_arm_defaults = [
        ("RandomGenerator", 0.2),
        ("LLM_as_Generator_Lineage", 1.0),
        ("LLM_as_Generator_Semantics", 15.0),
    ]
    exp3_arms: list[str] = []
    exp3_weights: list[float] = []
    for label, weight in exp3_arm_defaults:
        if arm_enabled.get(label, False):
            exp3_arms.append(label)
            exp3_weights.append(weight)


    # --- TSG-level parameters (orchestration & training cadence) ---
    tsg_parameters = {

        # TSG: 
        "execution_budget": execution_budget,
        "random_search": random_search,
        "generator_type": "LLM_as_Generator",  # Only generating mode is supported.
        "generator_selection_strategy": "EXP3", # "EXP3" or "MINROBUSTNESS"

        # ── EXP3: balance LLM vs Random via multi-armed bandit ──
        "exp3_arms": exp3_arms,  # PURPOSE: define arm order (identifier flags can ablate arms, e.g. '_nosemantics').
                                  # RANGE: list[str], ensure any custom arm order matches exp3_weight.
        "exp3_weight": exp3_weights,  # PURPOSE: initial arm weights (kept in sync with exp3_arms).

        "exp3_gamma": None,         # PURPOSE: override exploration mix; None keeps the adaptive closed-form default.
                                    # RANGE: 0.0–1.0 or None for adaptive calculation.
                                    # EFFECT: Fixed gamma holds a constant adversarial mix; auto scales with budget and arm count.

        "exp3_epsilon": 0.1,       # PURPOSE: base exploration rate (probability mass for non-greedy behavior).
                                    # RANGE: 0.0–0.3 typical (0 disables extra exploration).
                                    # EFFECT: ↑ slows early commitment, keeps Random sampled; ↓ commits to the better arm faster.

        "exp3_epsilon_min_close": 0.01,  # PURPOSE: minimum ε when close to threshold τ.
                                        # RANGE: 0.0–exp3_epsilon (small nonzero recommended).
                                        # EFFECT: Ensures a small Random floor near τ so we don’t get stuck.

        "exp3_eta": 0.15,            # PURPOSE: learning rate in EXP3 weight update.
                                    # RANGE: ~0.1–0.4 typical (higher = faster, more volatile).
                                    # EFFECT: ↑ reacts faster to recent rewards (risk of oscillation); ↓ more stable, slower shifts.

        "exp3_importance_clip": 3.0, # PURPOSE: cap the importance ratio (reward / p_mix) in the update.
                                    # RANGE: {0 to disable, or ~3–8}. 
                                    # EFFECT: Lower clip reduces weight explosions on rare/low-prob draws; higher clip allows larger jumps.

        "exp3_weight_decay": 0.995,   # PURPOSE: multiplicative decay applied to all EXP3 arm weights each step.
                        # RANGE: 0.90–1.0 typical (1.0 disables decay).
                        # EFFECT: Values <1 slowly forget old preferences so exploration can rebound after plateaus.

        "exp3_stagnation_patience": 1500,  # PURPOSE: steps without meaningful gains before triggering stagnation handling.
                # RANGE: 4–30 typical.
                # EFFECT: Longer patience waits for progress; shorter reacts quicker to slowdowns.

        "exp3_stagnation_patience_min": 6,  # PURPOSE: lower bound the controller enforces when auto-tuning patience.
            # RANGE: 1–10 typical.
            # EFFECT: Prevents auto-patching from collapsing patience below workable levels.

        "exp3_stagnation_patience_max": 45,  # PURPOSE: upper bound the controller enforces when auto-tuning patience.
            # RANGE: 20–60 typical.
            # EFFECT: Caps stagnation patience so auto-patching cannot drift into very slow reaction times.

        "exp3_stagnation_tol_factor": 0.005,  # PURPOSE: fraction of global scale defining what counts as meaningful progress.
                # RANGE: 0.0–0.1 typical.
                # EFFECT: Larger factor demands bigger improvements to reset stagnation; smaller is more forgiving.

        "exp3_stagnation_min_tol": 1e-4,  # PURPOSE: floor for tolerance so microscopic deltas can still be ignored.
                # RANGE: 1e-6–1e-3 typical.
                # EFFECT: Prevents noise at tiny robustness scales from resetting stagnation.

        "exp3_stagnation_epsilon_boost": 0.02,  # PURPOSE: exploration rate enforced when stagnating.
                # RANGE: 0.05–0.5 typical.
                # EFFECT: Higher boost forces more Random draws once progress stalls.

        "exp3_stagnation_reward_scale": 0.20,  # PURPOSE: dampen rewards while stagnating to reduce over-crediting.
                # RANGE: 0.1–0.5 typical.
                # EFFECT: Lower scale penalises complacency; higher keeps rewards closer to normal.

        "exp3_stagnation_force_random": False,  # PURPOSE: force a Random draw once stagnation patience is exceeded.
                # RANGE: {True, False}.
                # EFFECT: When True, guarantees an exploratory sample as soon as stagnation triggers.

        "exp3_reward_distance_ref": 5e-4,  # PURPOSE: scaling factor when turning robustness distance changes into EXP3 rewards.
        # RANGE: 1e-4–0.1 typical (smaller magnifies improvements; larger damps effect).
        # EFFECT: Sets the denominator for distance deltas so the bandit reacts to meaningful gains.

        "exp3_reward_ref_window": 50,  # PURPOSE: length of the rolling window used for reward scale estimation.
        # RANGE: 20–200 typical (must be >= exp3_reward_ref_window_min).
        # EFFECT: Larger windows smooth more but react slower; smaller windows follow volatility closely.

        "exp3_reward_ref_window_min": 10,  # PURPOSE: minimum samples required before quartile-based scaling activates.
        # RANGE: 5–exp3_reward_ref_window typical.
        # EFFECT: Prevents unstable scaling when the run is just starting.

        "exp3_reward_ref_growth_cap": 1.1,  # PURPOSE: cap on how quickly the reference scale can expand step-to-step.
        # RANGE: ≥1.0 (1.05–1.25 typical).
        # EFFECT: Limits runaway growth when a single outlier appears.

        "exp3_reward_ref_floor": 1e-9,  # PURPOSE: floor for the reward reference scale.
        # RANGE: 1e-12–1e-6 typical.
        # EFFECT: Keeps the reward signal numerically stable even when robustness is extremely small.

        "exp3_reward_signal_spread_ratio": 0.2,  # PURPOSE: fractional spread of the reward reference window to activate learning.
        # RANGE: 0.05–0.5 typical.
        # EFFECT: Requires a minimum IQR spread before the controller treats the signal as informative.

        "exp3_reward_ref_decay_rate": 0.92,  # PURPOSE: multiplicative decay applied to the reference scale when stagnating.
        # RANGE: 0.8–0.99 typical.
        # EFFECT: Pulls the scale toward the global best when progress stalls to regain sensitivity.

        "exp3_reward_ref_decay_interval": 6,  # PURPOSE: cooldown between reward reference decay applications.
        # RANGE: 0–20 typical (0 applies decay every step).
        # EFFECT: Avoids over-decaying the scale during brief slowdowns.

        "exp3_distance_history": 100,  # PURPOSE: cap robustness history length when estimating scales.
        # RANGE: ≥10 integers.
        # EFFECT: Larger buffers smooth global scale estimates; smaller keeps the controller responsive to shifts.

        "exp3_escape_local_patience": None,  # PURPOSE: number of LLM exploitation steps allowed within an escape cycle before re-triggering Track 2.
        # RANGE: 1–10 typical; use ≈ stagnation_patience / 3 for balance.
        # EFFECT: Higher patience lets escape exploration linger longer on a branch; lower restarts Track 2 more aggressively.

        "exp3_escape_local_patience_min": 2,  # PURPOSE: minimum escape patience permitted when auto-tuning.
        # RANGE: 1–4 typical.
        # EFFECT: Guarantees the controller keeps at least a couple of exploit steps before re-triggering escapes.

        "exp3_escape_local_patience_max": 15,  # PURPOSE: maximum escape patience permitted when auto-tuning.
        # RANGE: 8–30 typical.
        # EFFECT: Prevents escape cycles from becoming excessively long after repeated boosts.

        "exp3_escape_autotune_failure_window": 3,  # PURPOSE: recent cycles tracked for failure-rate analysis.
        # RANGE: 1–5 typical.
        # EFFECT: Smaller window reacts to current behaviour; larger averages across more history.

        "exp3_escape_autotune_success_window": 3,  # PURPOSE: recent cycles tracked for success-rate analysis.
        # RANGE: 1–5 typical.
        # EFFECT: Align with failure window to balance responsiveness and stability.

        "exp3_escape_autotune_success_threshold": 2,  # PURPOSE: minimum successes in the success window before boosting patience is considered safe.
        # RANGE: 1–window typical.
        # EFFECT: Higher threshold requires more consistent wins before patience increases.

        "exp3_lineage_plateau_enabled": True,  # PURPOSE: enable guard that cools down lineages repeatedly tweaking only the last segment without gains.
        # RANGE: {True, False}.
        # EFFECT: When False, controller behaves as before with no lineage-level cooldowns.

        "exp3_lineage_plateau_delta": 1e-3,  # PURPOSE: minimum robustness improvement required to reset the lineage cooldown counter.
        # RANGE: ≥0. Smaller tolerates micro gains; larger demands clearer progress.

        "exp3_lineage_plateau_limit": 5,  # PURPOSE: consecutive non-improving attempts allowed for the same lineage pattern before forcing an escape.
        # RANGE: integer ≥0 (0 disables the guard even if enabled).

        "exp3_lineage_plateau_precision": 3,  # PURPOSE: decimal places used when grouping lineage prefixes (e.g., first/mid plateaus) into the same pattern.
        # RANGE: integer ≥0. Lower values widen the grouping; higher values require closer matches.

        "exp3_lineage_plateau_cooldown_steps": 3,  # PURPOSE: optional cooldown window after a guard trigger before the same pattern is counted again.
        # RANGE: integer ≥0 (0 = no cooldown).

        "exp3_window_shrink_target": "auto",  # PURPOSE: distance-to-τ cutoff for near-threshold mode (number or "auto").
                        # RANGE: float > 0 for fixed cutoff, or "auto" to infer from observed robustness scale.
                        # EFFECT: Automatic mode adapts to per-run robustness magnitude via running IQR/std; fixed values keep the prior behavior.

        "exp3_window_shrink_cap": 0.20,  # PURPOSE: maximum near-threshold cutoff when auto mode is enabled.
            # RANGE: 0.05–0.5 typical.
            # EFFECT: Prevents the adaptive target from growing beyond practical scales; ignored for fixed targets.

        "exp3_window_min": 5,        # PURPOSE: per-arm reward smoothing window size when near τ.
                                    # RANGE: 1–7 typical (1 = no smoothing).
                                    # EFFECT: Larger window adds inertia (smoother, slower shifts); smaller reacts faster but can thrash.

        "exp3_window_max": None,     # PURPOSE: cap smoothing window length (None lets history length define the ceiling).
                                    # RANGE: ≥1 or None for no cap.
                                    # EFFECT: Lower caps force shorter averaging windows even when history grows large.

        "exp3_prior_enabled": True,  # PURPOSE: blend a mild prior toward LLM when near τ.
                                    # RANGE: {True, False}.
                                    # EFFECT: When True, helps finalize exploitation close to τ; set False for pure data-driven probs.

        "exp3_prior_llm_bias": 0.7,  # PURPOSE: prior mass on LLM in the near-τ prior distribution.
                                    # RANGE: 0.5–0.9 typical (only used if prior enabled).
                                    # EFFECT: Higher biases probabilities more toward LLM near τ.

        "exp3_prior_alpha": 0.10,    # PURPOSE: blend strength of the prior vs learned probs near τ.
                                    # RANGE: 0.0–0.3 typical (0 disables effect even if prior_enabled=True).
                                    # EFFECT: Higher alpha = stronger nudge toward LLM near τ.

        "exp3_suggestion_interval": 1500,  # PURPOSE: emit EXP3 tuning metrics/suggestions every N steps (None disables).
                        # RANGE: None or positive int (e.g., 100).
                        # EFFECT: When set, controller logs data-driven parameter advice without mutating state.

        "exp3_auto_patch_threshold": 0.50,  # PURPOSE: relative change required before auto-applying controller suggestions.
            # RANGE: ≥0.0 floats (e.g., 0.5 = 50% change).
            # EFFECT: Larger values reduce automatic adjustments; 0 disables auto-patching entirely.


        #############MINROBUSTNESS##################MINROBUSTNESS#####################MINROBUSTNESS##################    
        # ── MINROBUSTNESS: simple distance-annealed selector (used if generator_selection_strategy="MINROBUSTNESS") ──
        "selector_epsilon_floor": 0.05,  # PURPOSE: hard minimum probability to pick Random when close to τ.
                                        # RANGE: 0.0–0.1 typical.
                                        # EFFECT: Ensures exploration never vanishes.

        "selector_epsilon_max": 0.25,    # PURPOSE: maximum exploration when far from τ.
                                        # RANGE: 0.05–0.3 typical.
                                        # EFFECT: Higher = more Random when far; lower = earlier favor to LLM.

        "selector_distance_ref": 0.20,   # PURPOSE: distance scale that defines “close” vs “far” from τ.
                                        # RANGE: 0.05–0.3 typical, match robustness scale.
                                        # EFFECT: Smaller = treat “close” more strictly (faster reduction of exploration).

        "selector_distance_beta": 1.5,   # PURPOSE: curvature of ε(distance); 1=linear, >1 steeper near ref.
                                        # RANGE: 1.0–3.0 typical.
                                        # EFFECT: Higher beta shrinks exploration faster as you approach τ.


        # Grouped sub-parameters
        "generator_parameters": generator_parameters,
        "client_parameters": client_parameters,
        "prompt_parameters": prompt_parameters,
        "output_resample_frequency": 1,  # Default is to use the real STL evaluation frequency based on the formula
        "output_data": False,  # Whether to feed LLM prompts with raw output data from simulations
        "check_point_id": None

    }

    return tsg_parameters    
