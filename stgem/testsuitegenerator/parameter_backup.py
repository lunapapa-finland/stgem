def get_LLM_parameters(identifier, execution_budget=None):
    """Return preset LLM-based generator parameters.

    Supported identifier formats:
        * default_<token>_<RandomSearchMethod> → mock LLM with arm token combination, RandomSearchMethod must be uniform.
        * openai_<model>_<effort>_<token>_<RandomSearchMethod> → Real(openai) LLM with arm token combination, RandomSearchMethod must be uniform.
    """

    if execution_budget is None:
        execution_budget = 1000 # Default budget
    elif execution_budget is not None and execution_budget < 1:
        raise ValueError("The execution budget must be positive.")

    # Parse identifier and collect arm token/random-search settings.
    allowed_tokens = {"rsl", "s", "l", "r", "rs", "rl", "sl"}
    model_info: list[str] | None = None
    random_search = None
    arm_token = None

    ident_lower = identifier.lower()
    if ident_lower.startswith("default_"):
        parts = identifier.split("_")
        if len(parts) != 3: raise ValueError("Expected 'default_<token>_<RandomSearchMethod>'")
        _, arm_token, random_search = [p.lower() for p in parts]
        if arm_token not in allowed_tokens: raise ValueError(f"Unknown arm token '{arm_token}'")
        if random_search != "uniform": raise ValueError("Only 'uniform' is supported for RandomSearchMethod")
    elif ident_lower.startswith("openai_"):
        parts = identifier.split("_")
        if len(parts) != 5: raise ValueError("Expected 'openai_<model>_<effort>_<token>_uniform'")
        _, model, effort, arm_token, random_search = [p.lower() for p in parts]
        if arm_token not in allowed_tokens: raise ValueError(f"Unknown arm token '{arm_token}'")
        if random_search != "uniform": raise ValueError("Only 'uniform' supported for RandomSearchMethod")
        model_info = ["openai", model, effort]
    else:
        raise ValueError("Identifier must start with 'default_' or 'openai_'")

    # --- Parameter Groups ---

    generator_parameters = {
        "llm_generation_configuration": {"mode": "generating"},
        "duplicate_filter": {"atol": 1e-4, "rtol": 1e-6, "patience": 6},
    }

    client_parameters = {
        "model_type": "default", "api_key": "Mockkey", "model": "MockModel",
        "llm_temperature": 0.1, "max_output_tokens": 500000, "top_p": 0.0,
        "frequency_penalty": 0.0, "presence_penalty": 0.0,
        "generating_reasoning": {"effort": "low"},
        "base_url": None, "log_base_dir": "./runs",
        "interaction_log_filename": "llm_interactions.jsonl",
        "use_uuid_subdir": True, "run_id": None,
    }

    prompt_parameters = {
        "yaml_path": "./stgem/testgenerator/llm/config/prompt_builder.yaml",
        "reason_words_limit": 20,
    }
    
    exp3_parameters = {
        "gamma": 0.1, "epsilon": 0.10, "eta": 0.15,
        "importance_clip": 3.0, "weight_decay": 0.995,
        "epsilon_min_close": 0.02,
    }
    
    reward_parameters = {
        "reward_distance_ref": 5e-4, "reward_ref_window": 50, "reward_ref_window_min": 10,
        "reward_ref_growth_cap": 1.1, "reward_ref_floor": 1e-9, "signal_spread_ratio": 0.2,
        "ref_decay_rate": 0.92, "ref_decay_interval": 6,
        "distance_history": 100,
    }
    
    stagnation_parameters = {
        "patience": 12, "patience_min": 6, "patience_max": 45,
        "tol_factor": 0.005, "min_tol": 1e-4, "epsilon_boost": 0.2,
        "reward_scale": 0.20, "force_random": False,
        "escape_policy": {
            "rank_weight": 1.0, "descendant_weight": 0.2, "recency_weight": 0.0,
            "random_bonus": -2.0, "random_tolerance": 0.01,
            "similarity_threshold": 0.02, "similarity_penalty": 1.0,
            "no_improve_weight": 0.05, "retry_penalty": 1.0, "random_override": True,
        },
        "escape_autotune": {
            "failure_window": 3, "success_window": 3, "success_threshold": 2,
            "local_patience": None, "local_patience_min": 2, "local_patience_max": 15,
        },
        "lineage_plateau": {
            "enabled": True, "delta": 1e-3, "limit": 5,
            "precision": 3, "cooldown_steps": 3,
        }
    }
    
    selector_parameters = {
        "epsilon_floor": 0.05, "epsilon_max": 0.25,
        "distance_ref": 0.20, "distance_beta": 1.5,
    }

    if model_info and model_info[0] == "openai":
        client_parameters.update({
            "model_type": model_info[0],
            "api_key": os.getenv("OPENAI_API_KEY"), "model": model_info[1],
            "use_response_format_json": True,
            "generating_reasoning": {"effort": model_info[2]},
        })

    allowed_arm_sets = {
        "rsl": ["RandomGenerator", "LLM_as_Generator_Lineage", "LLM_as_Generator_Semantics"],
        "r": ["RandomGenerator"], "s": ["LLM_as_Generator_Semantics"],
        "l": ["LLM_as_Generator_Lineage"], "rs": ["RandomGenerator", "LLM_as_Generator_Semantics"],
        "rl": ["RandomGenerator", "LLM_as_Generator_Lineage"],
        "sl": ["LLM_as_Generator_Lineage", "LLM_as_Generator_Semantics"],
    }
    exp3_arms = allowed_arm_sets.get(arm_token, [])

    tsg_parameters = {
        "execution_budget": execution_budget, "random_search": random_search,
        "generator_type": "LLM_as_Generator",
        "generator_selection_strategy": "EXP3",
        "exp3_arms": exp3_arms,
        "exp3_weight": {}, # Weights can be configured per arm if needed
        "output_data": False, "check_point_id": None,
        
        # Grouped parameters
        "generator_parameters": generator_parameters,
        "client_parameters": client_parameters,
        "prompt_parameters": prompt_parameters,
        "exp3_parameters": exp3_parameters,
        "reward_parameters": reward_parameters,
        "stagnation_parameters": stagnation_parameters,
        "selector_parameters": selector_parameters,
    }

    return tsg_parameters
