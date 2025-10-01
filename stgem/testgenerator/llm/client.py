import json
import random
import re
from typing import Dict, Any

from stgem.testgenerator.llm.base_client import LLMClientBase


class LLM_Client(LLMClientBase):
    """Default mock client implementation used in tests.

    Inherits logging/setup helpers from LLMClientBase and focuses on
    producing deterministic mock responses based on prompt_type.
    """

    def send_request(self, prompt: str, context: Dict[str, Any] | None = None) -> str:
        # Mock/default behavior without external API dependencies.
        prompt_l = prompt.lower()
        context = context or {}
        # Prefer strict context-driven classification; allow opt-out via parameter for back-compat
        strict_context = bool(self.parameters.get("context_only_classification", True))

        prompt_type = "generation"
        if strict_context:
            # If caller provides an explicit type, trust it fully
            if context.get("prompt_type"):
                prompt_type = str(context.get("prompt_type")).lower()
            else:
                # Infer from is_training + role only
                if context.get("is_training") is True:
                    role = str(context.get("role") or "").lower()
                    if "policy_updater" in role:
                        prompt_type = "policy_update"
                    else:
                        prompt_type = "strategy_update"
                else:
                    prompt_type = "generation"
        else:
            # Legacy heuristic mode as a safety net if strict mode is disabled
            is_policy = ("policy update" in prompt_l) or ("parameter update" in prompt_l)
            asks_json = (
                ("return only a valid json" in prompt_l)
                or ("return json" in prompt_l)
                or ("keys 'input'" in prompt_l)
                or ("keys \"input\"" in prompt_l)
            )
            is_strategy_training = (
                (
                    (("refine" in prompt_l) and ("strategy" in prompt_l))
                    or ("free form of searching strategies" in prompt_l)
                    or ("free-form searching strategy" in prompt_l)
                    or ("free form searching strategy" in prompt_l)
                    or ("refine the searching strategies" in prompt_l)
                    or ("refine the searching strategy" in prompt_l)
                    or ("you will refine a free-form searching strategy" in prompt_l)
                    or ("return a concise numbered list" in prompt_l)
                )
            ) and (not asks_json) and (not is_policy)
            if context.get("is_training") is True:
                role = str(context.get("role") or "").lower()
                if "policy_updater" in role:
                    prompt_type = "policy_update"
                elif "generator" in role:
                    prompt_type = "strategy_update"
                else:
                    prompt_type = "strategy_update" if not is_policy else "policy_update"
            else:
                if is_policy:
                    prompt_type = "policy_update"
                elif is_strategy_training:
                    prompt_type = "strategy_update"
                else:
                    prompt_type = "generation"

        # Strategy refinement request
        if prompt_type == "strategy_update":
            strategies = [
                {
                    "strategy1": "1) Explore boundaries. 2) Perturb best-so-far. 3) Increase focus near low robustness.",
                    "strategy2": "1) Uniform sampling. 2) Zoom into promising regions. 3) Balance exploration/exploitation.",
                },
                {
                    "strategy1": "1) Latin hypercube warmup. 2) Boundary sweep.",
                    "strategy2": "1) Local Gaussian perturbations near best r.",
                },
                {
                    "strategy1": "1) Edge probing. 2) Focus around low-r clusters.",
                    "strategy2": "1) Add noise to top-k inputs.",
                },
            ]
            response = json.dumps(random.choice(strategies), ensure_ascii=False)
            self._log_interaction(prompt_type, prompt, response, context)
            return response

        # Policy update request expects JSON of tunable parameters
        if prompt_type == "policy_update":
            # Try to parse current policy snapshot from the prompt for trend-aware adjustments
            cur = {
                "sampler_temperature": 1.0,
                "exploration_weight": 0.5,
                "boundary_focus": 0.2,
                "perturbation_scale": 0.1,
                "selection_pressure": 0.8,
            }
            try:
                m = re.search(r"Current policy:\s*\{([^}]*)\}", prompt, re.IGNORECASE | re.DOTALL)
                if m:
                    body = "{" + m.group(1) + "}"
                    body_jsonish = body.replace("'", '"')
                    parsed = json.loads(body_jsonish)
                    for k in cur:
                        if k in parsed:
                            cur[k] = float(parsed[k])
                        # legacy key 'temperature'
                        if k == "sampler_temperature" and "temperature" in parsed:
                            cur[k] = float(parsed["temperature"])
            except Exception:
                pass

            # Parse robustness history from lines like ... r=<float>
            r_vals = []
            try:
                for r_str in re.findall(r"r=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", prompt):
                    r_vals.append(float(r_str))
            except Exception:
                r_vals = []

            # Compute a simple trend: compare mean of last few vs first few
            trend = 0.0
            if len(r_vals) >= 6:
                first = sum(r_vals[:3]) / 3
                last = sum(r_vals[-3:]) / 3
                trend = last - first  # negative means improvement (lower r)

            # Propose bounded, small updates based on trend
            def clamp(v, lo, hi):
                return max(lo, min(hi, v))

            upd = {}
            if trend < 0:  # improving: lean exploitation
                upd["exploration_weight"] = clamp(cur["exploration_weight"] - 0.05, 0.0, 1.0)
                upd["selection_pressure"] = clamp(cur["selection_pressure"] + 0.05, 0.0, 1.0)
                upd["perturbation_scale"] = clamp(cur["perturbation_scale"] - 0.01, 0.01, 1.0)
                upd["boundary_focus"] = clamp(cur["boundary_focus"] + 0.05, 0.0, 1.0)
                upd["sampler_temperature"] = clamp(cur["sampler_temperature"] - 0.05, 0.1, 5.0)
            else:  # stagnating/worsening: explore more
                upd["exploration_weight"] = clamp(cur["exploration_weight"] + 0.05, 0.0, 1.0)
                upd["selection_pressure"] = clamp(cur["selection_pressure"] - 0.05, 0.0, 1.0)
                upd["perturbation_scale"] = clamp(cur["perturbation_scale"] + 0.02, 0.01, 1.0)
                upd["boundary_focus"] = clamp(cur["boundary_focus"] + 0.02, 0.0, 1.0)
                upd["sampler_temperature"] = clamp(cur["sampler_temperature"] + 0.05, 0.1, 5.0)

            # Randomly update a subset to mimic partial updates
            keys = list(upd.keys())
            random.shuffle(keys)
            k = random.randint(2, len(keys))
            update = {kk: round(upd[kk], 3) for kk in keys[:k]}

            response = json.dumps(update)
            self._log_interaction(prompt_type, prompt, response, context)
            return response

        # Generation request: return a strict JSON candidate regardless of phrasing when in generation mode
        if self.prompt_builder is not None and prompt_type == "generation":
            d = getattr(self.prompt_builder, "input_dimension", 1)
            vec = [round(random.uniform(-1.0, 1.0), 6) for _ in range(d)]
            est = round(random.uniform(0.0, 1.0), 6)
            response = json.dumps({"input": vec, "est_r": est, "reason": "boundary sweep"})
            self._log_interaction(prompt_type, prompt, response, context)
            return response

        # Default fallback
        response = "Use balanced exploration and local perturbations around best candidates."
        self._log_interaction(prompt_type, prompt, response, context)
        return response