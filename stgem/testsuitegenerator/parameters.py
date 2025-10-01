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

    import os  # Import here to avoid global import

    if execution_budget is None:
        execution_budget = 50
    elif execution_budget is not None and execution_budget < 1:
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

    random_search_proportion = 0.1 # 10% of the budget for initial random search
    lhs_samples = int(random_search_proportion * execution_budget) + 1 # +1 to ensure at least one sample

    # --- Generator parameters (local policy / sampler knobs) ---
    # These control how candidates are sampled locally and what history is summarized.
    # NOTE: Do not confuse generator 'sampler_temperature' with the LLM API 'llm_temperature' in client parameters.
    generator_parameters = {
        # Generator: number of best candidates used per iteration to summarize history in prompts/sampling
        "k": 20,
        # Generator/Policy knob (LOCAL SAMPLER): exploration temperature (NOT the LLM API temp)
        "default_policy_for_llm_as_policy_updater": {
            # Range clamped at runtime to [0.1, 5.0]. Higher = more exploratory local proposals.
            "sampler_temperature": {
                "value": 1.0,
                "range": [0.1, 5.0]
            },
            # Generator/Policy knob: weight of exploring vs exploiting best-so-far
            "exploration_weight": {
                "value": 0.5,
                "range": [0.0, 1.0]
            },
            # Generator/Policy knob: focus near boundaries of the normalized input space
            "boundary_focus": {
                "value": 0.2,
                "range": [0.0, 1.0]
            },
            # Generator/Policy knob: local perturbation magnitude in normalized units
            "perturbation_scale": {
                "value": 0.1,
                "range": [0.0, 1.0]
            },
            # Generator/Policy knob: bias toward selecting top-scoring candidates
            "selection_pressure": {
                "value": 0.8,
                "range": [0.0, 1.0]
            }
        },
        "default_strategy_for_llm_as_generator": {
            "strategy1": "test1",
            "strategy2": "test2",
        }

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
        "llm_temperature": 0.7,
        # Client/API: token and sampling controls
        "max_tokens": 500000,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "n": 1,
        "stop": None,
        # Client/API: network robustness
        "timeout": 60,
        "retries": 3,
        "retry_delay": 5,
        # Logging: base directory for per-run logs (a UUID subdir is created by default)
        "log_base_dir": "./runs",
        # Logging: interactions log filename (inside the run_id directory by default)
        "interaction_log_filename": "llm_interactions.jsonl",
        # Logging: version filenames (resolved to full paths with run_id at setup time)
        "strategy_version_log_filename": "llm_strategy_versions.jsonl",
        "policy_version_log_filename": "llm_policy_versions.jsonl",
        # Logging: organize logs under <log_base_dir>/<run_id>/ by default
        "use_uuid_subdir": True,
        # Logging: supply a fixed run_id (UUID string) or leave None to auto-generate
        "run_id": None,
        # Client/API: toggle real API usage (False keeps the mock client)
        "use_real_api": False,
    }

    # --- Prompt parameters (prompt building & constraint summaries) ---
    prompt_parameters = {
        # Prompt: path to YAML template with header/body for different prompt types
        "yaml_path": "./stgem/testgenerator/llm/config/prompt_builder.yaml",
        # Prompt: enforce simple JSON schema checks (length, ranges) on LLM outputs
        "enforce_json_schema": True,
        # Prompt: cap the number of words the model may use in the 'reason' field per candidate
        "reason_words_limit": 20,
        # Prompt: policy rules to inform LLM and to post-repair candidates (time-series, correlations)
        # Defaults keep behavior unchanged; override per benchmark as needed.
        "policy_rules": {
            # Rules: infer time groups via name prefix+index (e.g., y0, y1, ...)
            "group_by_prefix": True,
            # Rules: cap per-step change in normalized space; None disables
            "max_step_change": None,
            # Rules: enable monotonic trend enforcement within time groups
            "monotonic": False,
            # Rules: trend direction if monotonic (None | "increasing" | "decreasing")
            "monotonic_trend": None,
            # Rules: hard projection vs soft nudging for monotonicity violations
            "monotonic_hard": True,
            # Rules: soft correlation hints by prefix, e.g., [("throttle", "speed")]
            "positive_correlation_prefixes": [],
            "negative_correlation_prefixes": [],
        },
    }

    # --- Identifier-specific overrides ---
    match main_id:
        case "openai":
            client_parameters.update({
                "model_type": "openai",
                # Do NOT hardcode secrets; rely on env var OPENAI_API_KEY
                "api_key": os.getenv("OPENAI_API_KEY", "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"),
                # Default to a current JSON-capable model; override as needed
                "model": "gpt-5",
                # Encourage strict JSON in responses for generation/policy prompts
                "use_response_format_json": True,
            })
        case "mock":
            client_parameters.update({
                "model_type": "default",
                "model": "MockModel",
                "use_real_api": False,
            })
                
        case "default":
            # Already set as defaults
            pass
            
        case _:
            raise ValueError(f"Unknown identifier '{main_id}'")

    # --- TSG-level parameters (orchestration & training cadence) ---
    tsg_parameters = {
        # TSG: total test executions allowed
        "execution_budget": execution_budget,
        # TSG: share of budget used for initial random search (uniform/LHS)
        "random_search_proportion": random_search_proportion,
        # TSG: initial random search type ('uniform' or 'lhs')
        "random_search": random_search,
        # TSG: number of LHS samples for the initial phase (derived from budget)
        "lhs_samples": lhs_samples,
        # TSG: how often to ask the LLM to update policy/strategy after the random phase
        "policy_update_frequency": max(10, int((1 - random_search_proportion) * execution_budget / 5)),
        # TSG: LLM mode (default: policy updater). Tests may override this.
        "generator_type": "LLM_as_Policy_Updater",  # or "LLM_as_Generator"

        # Grouped sub-parameters
        "generator_parameters": generator_parameters,
        "client_parameters": client_parameters,
        "prompt_parameters": prompt_parameters
    }

    return tsg_parameters    
