import json
import time
from typing import Any, Dict, Optional, Tuple, List
import os, uuid

import numpy as np

from stgem import logging, SearchSpace
from stgem.testgenerator.model import Model as BaseModel
from stgem.testgenerator.llm.client import build_llm_client, LLMClientResult


class LLM_Model(BaseModel):
    default_parameters = {}

    def __init__(self, parameters: Optional[dict] = None):
        super().__init__(parameters=parameters or {})

        # Provider/model config
        p = self.parameters
        self.provider = p.get("provider", "mock")
        self.model_name = p.get("model_name", "gpt-4")
        self.api_key = p.get("api_key")
        self.temperature = float(p.get("temperature", 0.7))
        self.max_tokens = int(p.get("max_tokens", 500))
        self.top_p = float(p.get("top_p", 1.0))
        self.client_kwargs = p.get("client_kwargs", {"timeout": 30, "max_retries": 3})

        # Prompt toggles (we keep it minimal)
        self.prompt_cfg = p.get("prompt", {})
        self.include_contract_header = bool(self.prompt_cfg.get("include_contract_header", True))
        self.include_sut_summary = bool(self.prompt_cfg.get("include_sut_summary", True))
        self.include_discipline = bool(self.prompt_cfg.get("include_discipline", True))
        self.include_history = bool(self.prompt_cfg.get("include_history", True))

        # History compaction defaults (used in train(); candidate can omit history for simplicity)
        self.history_compaction = self.prompt_cfg.get("history_compaction", {"k_best": 10, "last_n": 20})

        # Internal
        self._client = None
        self._names: List[str] = []
        self._ranges: Dict[str, Tuple[float, float]] = {}
        self._dimension: int = 0
        self._cand_seq = 0


        # From generator parameters (injected by LLM generator)
        self._mode = "llm_as_a_generator"
        self._discipline: Dict[str, Any] = {
            "enforce_bounds": True, "rounding": 3, "no_duplicates": True, "no_repeat_tol": 1e-6
        }
        self._history_window = {"k_best": 10, "last_n": 20}
        self._schemas = {
            "candidate": {"name": "stgem.candidate", "version": "1.0.0"},
            "policy": {"name": "stgem.policy", "version": "1.0.0"},
            "policy_update": {"name": "stgem.policy_update", "version": "1.0.0"},
        }

        self._policy_revision = 0

        self.policy_revisioning = self.parameters.get("policy_revisioning", {
            "snapshot_enabled": False,
            "snapshot_dir": "runs/{run_id}/policy/{policy_id}",
            "max_history_records": 1000
        })
        self._snapshot_enabled = bool(self.policy_revisioning.get("snapshot_enabled", False))
        self._snapshot_dir_tmpl = self.policy_revisioning.get("snapshot_dir", "runs/{run_id}/policy/{policy_id}")
        self._run_id = time.strftime("%Y%m%d-%H%M%S")
        self._policy_id = str(uuid.uuid4())

        # policy state container
        self._policy_state: Dict[str, Any] = {}
        self._snap_dir: Optional[str] = None

    # --- lifecycle -----------------------------------------------------------

    def setup(self, search_space: SearchSpace):
        super().setup(search_space)
        iv = self.search_space.input_vector
        self._names = list(iv.names)
        self._cand_seq = 0  # reset per run
        self._ranges = {k: (float(v[0]), float(v[1])) for k, v in iv.ranges.items()}
        self._dimension = int(iv.dimension)
        
        # Get RNG from search space for reproducible sampling
        self._rng = self.search_space.rng if hasattr(self.search_space, 'rng') and self.search_space.rng else None
        
        # build client with tracing enabled (independent of provider)
        client_kwargs = dict(self.client_kwargs)
        client_kwargs.setdefault("trace_enabled", True)
        client_kwargs.setdefault("trace_dir", os.path.join("runs", self._run_id, "trace", self._policy_id))
        self._client = build_llm_client(
            provider=self.provider, model_name=self.model_name, api_key=self.api_key, **client_kwargs
        )

        # NOTE: Policy initialization moved to set_generator_parameters() 
        # to ensure mode is set correctly before policy creation

        # prepare snapshot dir
        if self._snapshot_enabled:
            snap_dir = self._snapshot_dir_tmpl.format(run_id=self._run_id, policy_id=self._policy_id)
            os.makedirs(snap_dir, exist_ok=True)
            self._snap_dir = snap_dir
            self._write_policy_snapshot()  # rev_0000.json
        else:
            self._snap_dir = None

        # build client with tracing enabled (independent of provider)
        client_kwargs = dict(self.client_kwargs)
        client_kwargs.setdefault("trace_enabled", True)
        client_kwargs.setdefault("trace_dir", os.path.join("runs", self._run_id, "trace", self._policy_id))
        self._client = build_llm_client(
            provider=self.provider, model_name=self.model_name, api_key=self.api_key, **client_kwargs
)


    def set_generator_parameters(self, gparams: Dict[str, Any]):
        self._mode = gparams.get("generator_mode", "llm_as_a_generator")
        if "discipline_defaults" in gparams and isinstance(gparams["discipline_defaults"], dict):
            self._discipline.update(gparams["discipline_defaults"])
        if "history_window" in gparams and isinstance(gparams["history_window"], dict):
            self._history_window.update(gparams["history_window"])
        if "json_contract" in gparams and isinstance(gparams["json_contract"], dict):
            jc = gparams["json_contract"]
            self._schemas["candidate"] = jc.get("candidate_schema", self._schemas["candidate"])
            self._schemas["policy"] = jc.get("policy_schema", self._schemas["policy"])
            self._schemas["policy_update"] = jc.get("policy_update_schema", self._schemas["policy_update"])

        # Initialize policy snapshot based on the correct generator mode (after mode is set)
        if self._mode == "llm_as_a_generator":
            # Mode 1: Start with minimal/empty policy - give LLM full freedom
            self._policy_state = {
                "$schema": self._schemas["policy"]["name"],
                "version": self._schemas["policy"]["version"],
                "policy_id": self._policy_id,
                "revision": 0,
                "parent_revision": None,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "compat": {"input_names": self._names, "dimension": self._dimension},
                "discipline": {},  # Empty - let LLM define everything
                "notes": "initial empty policy for free-form LLM generation",
            }
        else:  # llm_as_a_hyperheuristic_policy_updater
            # Mode 2: Start with structured policy - constrain LLM to parameter updates
            self._policy_state = {
                "$schema": self._schemas["policy"]["name"],
                "version": self._schemas["policy"]["version"],
                "policy_id": self._policy_id,
                "revision": 0,
                "parent_revision": None,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "compat": {"input_names": self._names, "dimension": self._dimension},
                "discipline": self._discipline,  # Use predefined discipline
                "operators": [  # Enhanced operator structure with temporal awareness
                    # Basic operators
                    {"id": "seg_shift", "weight": 0.1, "params": {"scope": "all", "mag": [-0.2, 0.2]}},
                    {"id": "amp_scale", "weight": 0.1, "params": {"scope": "all", "scale": [0.8, 1.2]}},
                    
                    # Temporal-aware operators for CPS/STL
                    {"id": "temporal_focus", "weight": 0.25, "params": {
                        "target_segments": [0, 1], "intensity": 1.8, "focus_type": "increase"
                    }},
                    {"id": "boundary_probe", "weight": 0.2, "params": {
                        "boundary_type": "upper", "margin": 0.02, "pattern": "early_segments"
                    }},
                    {"id": "temporal_pattern", "weight": 0.15, "params": {
                        "pattern": "spike_early", "intensity": 0.9
                    }},
                    {"id": "stl_violation_focus", "weight": 0.15, "params": {
                        "formula_type": "always_less_than", "critical_value": None, "strategy": "boundary_cross", "violation_segments": 2
                    }},
                    {"id": "segment_correlation", "weight": 0.05, "params": {
                        "correlation": "smooth", "strength": 0.6
                    }}
                ],
                "notes": "initial temporal-aware policy for CPS/STL falsification",
            }

    # --- training (policy rethink using ALL history) -------------------------

    def train(self, I: np.ndarray, O: np.ndarray, remaining: float = 1.0, **kwargs) -> Dict[str, Any]:
        payload = self._make_update_payload(I, O)
        res = self._call_json(payload, schema_hint=self._schemas["policy_update"], operation_context="train_policy_update")

        old_policy = dict(self._policy_state)
        disc_updates = {}

        if res and res.ok and isinstance(res.parsed, dict):
            # discipline tweaks
            disc_updates = res.parsed.get("discipline_updates", {}) or {}
            if isinstance(disc_updates, dict) and disc_updates:
                self._discipline.update(disc_updates)

            # updated policy (if provided)
            upd = res.parsed.get("updated_policy", {}) or {}
            compat_ok = isinstance(upd, dict) and upd.get("compat", {}).get("dimension") == self._dimension \
                        and upd.get("compat", {}).get("input_names") == self._names
            if compat_ok:
                self._policy_revision = int(self._policy_revision) + 1
                upd.setdefault("policy_id", self._policy_id)
                upd["revision"] = self._policy_revision
                upd["parent_revision"] = old_policy.get("revision", 0)
                upd["discipline"] = self._discipline  # keep in sync
                self._policy_state = upd
            else:
                # no valid updated_policy => bump revision of current state
                self._policy_revision = int(self._policy_revision) + 1
                self._policy_state["revision"] = self._policy_revision
                self._policy_state["parent_revision"] = old_policy.get("revision", 0)
                self._policy_state["discipline"] = self._discipline
        else:
            # failed call => still bump to mark cadence passed
            self._policy_revision = int(self._policy_revision) + 1
            self._policy_state["revision"] = self._policy_revision
            self._policy_state["parent_revision"] = old_policy.get("revision", 0)

        # snapshot & log
        if self._snap_dir:
            self._write_policy_snapshot()
            self._append_jsonl("policy_updates.jsonl", {
                "ts": time.time(),
                "policy_revision": self._policy_revision,
                "discipline_updates": disc_updates,
                "prompt_contract": payload.get("contract", {}),
                "summary": (res.parsed.get("summary") if res and res.ok and isinstance(res.parsed, dict) else None)
            })

        return {"policy_revision": self._policy_revision}


    # --- candidate generation ------------------------------------------------

    def generate_next(self, remaining: float = 1.0) -> Tuple[np.ndarray, Optional[float], Dict[str, Any]]:
        if self._mode == "llm_as_a_generator":
            # Mode 1: LLM generates candidates directly using updated policy
            payload = self._make_candidate_payload()
            
            # Include current policy state for LLM guidance
            if self._policy_state:
                payload["current_policy"] = dict(self._policy_state)
            
            # Include recent history for context
            if self.include_history and hasattr(self, 'search_space') and self.search_space:
                I = self.search_space.known_inputs()
                O = self.search_space.known_outputs()
                if len(I) > 0 and len(O) > 0:
                    # Use focused history for candidate generation
                    k = int(self._history_window.get("candidate_k_best", self._history_window.get("k_best", 5)))
                    n = int(self._history_window.get("candidate_last_n", self._history_window.get("last_n", 10)))
                    payload["recent_history"] = self._compact_from_arrays(I, O, best_k=k, last_n=n)
            
            res = self._call_json(payload, schema_hint=self._schemas["candidate"], operation_context="generate_candidate")

            # Fallback: uniform midpoints if no/invalid JSON
            cand: Dict[str, float] = {n: (lo + hi) / 2.0 for n, (lo, hi) in self._ranges.items()}
            est: Optional[float] = None

            if res and res.ok and isinstance(res.parsed, dict):
                ci = res.parsed.get("candidate_inputs", {})
                if isinstance(ci, dict):
                    # coerce & fill
                    for n in self._names:
                        lo, hi = self._ranges[n]
                        if n in ci:
                            try: cand[n] = float(ci[n])
                            except Exception: cand[n] = (lo + hi) / 2.0
                er = res.parsed.get("estimated_robustness", None)
                if isinstance(er, (int, float)):
                    est = float(er)

            cand = self._project_and_round(cand)
            nv = self._real_to_normalized(cand)
            if self._snap_dir:
                self._append_jsonl("candidates.jsonl", {
                    "ts": time.time(),
                    "seq": self._cand_seq,
                    "policy_revision": self._policy_revision,
                    "candidate": cand,
                    "normalized": nv.tolist(),
                    "estimated_robustness": est,
                    "generation_mode": "llm_direct"
                })
            self._cand_seq += 1
            return nv, est, {"mode": self._mode, "policy_revision": self._policy_revision}

        else:  # llm_as_a_hyperheuristic_policy_updater
            # Mode 2: Local sampler uses structured policy to generate candidates
            cand, est = self._sample_using_policy()
            nv = self._real_to_normalized(cand)
            if self._snap_dir:
                self._append_jsonl("candidates.jsonl", {
                    "ts": time.time(),
                    "seq": self._cand_seq,
                    "policy_revision": self._policy_revision,
                    "candidate": cand,
                    "normalized": nv.tolist(),
                    "estimated_robustness": est,
                    "generation_mode": "local_policy_based"
                })
            self._cand_seq += 1
            return nv, est, {"mode": self._mode, "policy_revision": self._policy_revision, "sampler": "local"}

    # --- prompt builders -----------------------------------------------------

    def _make_candidate_payload(self) -> Dict[str, Any]:
        p: Dict[str, Any] = {"task": "propose_next_candidate"}
        if self.include_contract_header:
            p["contract"] = {
                "schema": self._schemas["candidate"]["name"],
                "version": self._schemas["candidate"]["version"],
            }
        if self.include_sut_summary:
            p["sut"] = {
                "inputs": [{"name": n, "type": "real",
                            "domain": {"min": self._ranges[n][0], "max": self._ranges[n][1]}} for n in self._names],
                "objective": "minimize robustness",
            }
        if self.include_discipline:
            p["discipline"] = self._discipline

        # For Mode 1: Include current policy state for LLM to use as guidance
        if self._mode == "llm_as_a_generator" and self._policy_state:
            p["guidance_policy"] = {
                "revision": self._policy_revision,
                "strategy": self._policy_state.get("strategy", ""),
                "focus_areas": self._policy_state.get("focus_areas", []),
                "discipline": self._policy_state.get("discipline", {}),
                "notes": self._policy_state.get("notes", ""),
                # Include any free-form policy content
                **{k: v for k, v in self._policy_state.items() 
                   if k not in ["$schema", "version", "policy_id", "revision", "created_at", "compat"]}
            }
            p["instructions"] = [
                "Use the guidance_policy to inform your candidate generation",
                "Follow any strategy, focus areas, or patterns specified in the policy",
                "Generate candidates that align with the current policy direction"
            ]

        p["expected_response_format"] = {
            "candidate_inputs": {n: "float" for n in self._names},
            "estimated_robustness": "0..1", 
            "rationale": "string",
        }
        return p

    def _make_update_payload(self, I: np.ndarray, O: np.ndarray) -> Dict[str, Any]:
        p: Dict[str, Any] = {"task": "analyze_history_and_update_strategy"}
        p["contract"] = {
            "schema": self._schemas["policy_update"]["name"],
            "version": self._schemas["policy_update"]["version"],
        }
        
        # Include current policy in the payload
        p["current_policy"] = dict(self._policy_state)  # Send full current policy
        
        # Use comprehensive history for policy training
        k = int(self._history_window.get("train_k_best", self._history_window.get("k_best", 15)))
        n = int(self._history_window.get("train_last_n", self._history_window.get("last_n", 25)))
        p["history"] = self._compact_from_arrays(I, O, best_k=k, last_n=n)
        
        # Differentiate instructions based on mode
        if self._mode == "llm_as_a_generator":
            # Mode 1: Free-form policy updates
            p["ask"] = [
                "analyze search patterns in the history",
                "propose a completely new policy structure if needed", 
                "update discipline constraints as appropriate",
                "design any operators or strategies you think will help"
            ]
            p["constraints"] = "None - you have full freedom to redesign the policy structure"
        else:  # llm_as_a_hyperheuristic_policy_updater  
            # Mode 2: Constrained parameter updates only
            p["ask"] = [
                "analyze search patterns in the history",
                "adjust ONLY the weights and parameters of existing operators",
                "modify discipline values within reasonable bounds",
                "do NOT change the operator structure or add/remove operators"
            ]
            p["constraints"] = {
                "structure_locked": True,
                "allowed_changes": ["operator weights", "operator parameters", "discipline values"],
                "forbidden_changes": ["adding operators", "removing operators", "changing operator types"]
            }
            
        return p

    # --- history compaction (arrays -> real-domain dicts) --------------------

    def _compact_from_arrays(self, I: np.ndarray, O: np.ndarray, best_k: int, last_n: int) -> List[Dict[str, Any]]:
        if I is None or O is None or len(I) == 0:
            return []
        rows: List[Dict[str, Any]] = []
        for row, rob in zip(I, O):
            rows.append({"inputs": self._norm_row_to_real(row), "robustness": float(rob)})

        best = sorted(rows, key=lambda r: r["robustness"])[: max(0, best_k)]
        recent = rows[-max(0, last_n):]

        merged: List[Dict[str, Any]] = []
        seen = set()
        for r in best + recent:
            key = json.dumps(r, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            merged.append({"inputs": self._project_and_round(r["inputs"]), "robustness": r["robustness"]})
        return merged

    # --- local sampling for mode 2 --------------------------------------------

    def _sample_using_policy(self) -> Tuple[Dict[str, float], Optional[float]]:
        """
        Mode 2: Local sampler that uses the current policy to generate candidates.
        Interprets the operator-based policy structure and applies transformations.
        """
        # Get current policy operators or fall back to defaults
        operators = self._policy_state.get("operators", [])
        if not operators:
            # Fallback to temporal-aware defaults if policy lacks operators
            operators = [
                {"id": "seg_shift", "weight": 0.1, "params": {"scope": "all", "mag": [-0.2, 0.2]}},
                {"id": "temporal_focus", "weight": 0.3, "params": {"target_segments": [0, 1], "intensity": 1.5, "focus_type": "increase"}},
                {"id": "boundary_probe", "weight": 0.25, "params": {"boundary_type": "upper", "margin": 0.05, "pattern": "early_segments"}},
                {"id": "stl_violation_focus", "weight": 0.25, "params": {"formula_type": "always_less_than", "critical_value": 20, "strategy": "boundary_cross"}},
                {"id": "temporal_pattern", "weight": 0.1, "params": {"pattern": "spike_early", "intensity": 0.8}}
            ]

        # Start with a base candidate (uniform random or from a reference point)
        base_candidate = self._get_base_candidate()
        
        # Apply operators based on their weights
        total_weight = sum(op.get("weight", 0.0) for op in operators)
        if total_weight == 0:
            # No valid operators, return base candidate
            return base_candidate, 0.5

        # Weighted selection of operator to apply
        if self._rng:
            r = self._rng.rng_numpy.random() * total_weight
        else:
            r = np.random.random() * total_weight
        cumulative = 0.0
        selected_op = None
        
        for op in operators:
            cumulative += op.get("weight", 0.0)
            if r <= cumulative:
                selected_op = op
                break
        
        if selected_op is None:
            selected_op = operators[-1]  # fallback to last operator

        # Apply the selected operator
        modified_candidate = self._apply_operator(base_candidate, selected_op)
        
        # Estimate robustness based on distance from boundaries or center
        estimated_robustness = self._estimate_robustness(modified_candidate)
        
        return modified_candidate, estimated_robustness

    def _get_base_candidate(self) -> Dict[str, float]:
        """Get a base candidate to modify with operators."""
        # For now, use uniform random. Could be enhanced to use history analysis
        base = {}
        for name in self._names:
            lo, hi = self._ranges[name]
            if self._rng:
                base[name] = lo + self._rng.rng_numpy.random() * (hi - lo)
            else:
                base[name] = lo + np.random.random() * (hi - lo)
        return base

    def _apply_operator(self, candidate: Dict[str, float], operator: Dict[str, Any]) -> Dict[str, float]:
        """Apply a specific operator to transform the candidate."""
        op_id = operator.get("id", "")
        params = operator.get("params", {})
        result = dict(candidate)  # copy
        
        if op_id == "seg_shift":
            # Shift values by a magnitude
            mag_range = params.get("mag", [-0.1, 0.1])
            if self._rng:
                magnitude = mag_range[0] + self._rng.rng_numpy.random() * (mag_range[1] - mag_range[0])
            else:
                magnitude = mag_range[0] + np.random.random() * (mag_range[1] - mag_range[0])
            scope = params.get("scope", "all")
            
            if scope == "all":
                target_names = self._names
            else:  # subset
                k = min(params.get("k", 1), len(self._names))
                if self._rng:
                    target_names = self._rng.rng_numpy.choice(self._names, k, replace=False)
                else:
                    target_names = np.random.choice(self._names, k, replace=False)
            
            for name in target_names:
                lo, hi = self._ranges[name]
                range_size = hi - lo
                result[name] += magnitude * range_size
                
        elif op_id == "amp_scale":
            # Scale values by a factor
            scale_range = params.get("scale", [0.9, 1.1])
            if self._rng:
                scale = scale_range[0] + self._rng.rng_numpy.random() * (scale_range[1] - scale_range[0])
            else:
                scale = scale_range[0] + np.random.random() * (scale_range[1] - scale_range[0])
            scope = params.get("scope", "all")
            
            if scope == "all":
                target_names = self._names
            else:  # subset
                k = min(params.get("k", 1), len(self._names))
                if self._rng:
                    target_names = self._rng.rng_numpy.choice(self._names, k, replace=False)
                else:
                    target_names = np.random.choice(self._names, k, replace=False)
                
            for name in target_names:
                lo, hi = self._ranges[name]
                center = (lo + hi) / 2.0
                result[name] = center + (result[name] - center) * scale
                
        elif op_id == "freq_inject":
            # Inject frequency-based variations (simplified for scalar case)
            scope = params.get("scope", "subset")
            k = min(params.get("k", 2), len(self._names))
            if self._rng:
                target_names = self._rng.rng_numpy.choice(self._names, k, replace=False)
            else:
                target_names = np.random.choice(self._names, k, replace=False)
            
            for name in target_names:
                lo, hi = self._ranges[name]
                # Add sinusoidal variation
                if self._rng:
                    freq = 2.0 + self._rng.rng_numpy.random() * 4.0  # freq between 2-6
                    phase = self._rng.rng_numpy.random() * 2 * np.pi
                    amplitude = (hi - lo) * 0.1  # 10% of range
                    variation = amplitude * np.sin(freq * self._rng.rng_numpy.random() + phase)
                else:
                    freq = 2.0 + np.random.random() * 4.0  # freq between 2-6
                    phase = np.random.random() * 2 * np.pi
                    amplitude = (hi - lo) * 0.1  # 10% of range
                    variation = amplitude * np.sin(freq * np.random.random() + phase)
                result[name] += variation
        
        # === NEW CPS/STL-AWARE TEMPORAL OPERATORS ===
        elif op_id == "temporal_focus":
            # Focus modifications on specific temporal segments (e.g., early time critical for STL)
            time_segments = params.get("target_segments", [0])  # Which time segments to focus on
            intensity = params.get("intensity", 1.5)  # How much to modify
            focus_type = params.get("focus_type", "increase")  # "increase", "decrease", "spike"
            
            # Assume inputs are ordered temporally (x[0] = time segment 0, x[1] = time segment 1, etc.)
            sorted_names = sorted(self._names)  # Ensure consistent ordering
            
            for seg_idx in time_segments:
                if seg_idx < len(sorted_names):
                    name = sorted_names[seg_idx]
                    lo, hi = self._ranges[name]
                    current_val = result[name]
                    
                    if focus_type == "increase":
                        # Push toward upper bound
                        result[name] = current_val + (hi - current_val) * (intensity - 1.0) * 0.5
                    elif focus_type == "decrease":
                        # Push toward lower bound  
                        result[name] = current_val - (current_val - lo) * (intensity - 1.0) * 0.5
                    elif focus_type == "spike":
                        # Create a spike (push to boundary)
                        if self._rng:
                            result[name] = hi if self._rng.rng_numpy.random() > 0.5 else lo
                        else:
                            result[name] = hi if np.random.random() > 0.5 else lo
                            
        elif op_id == "boundary_probe":
            # Systematically probe near constraint boundaries for STL violations
            boundary_type = params.get("boundary_type", "upper")  # "upper", "lower", "both"
            margin = params.get("margin", 0.05)  # How close to boundary (as fraction of range)
            probe_pattern = params.get("pattern", "single")  # "single", "early_segments", "late_segments"
            
            sorted_names = sorted(self._names)
            
            if probe_pattern == "single":
                # Probe one segment near boundary
                if self._rng:
                    target_idx = self._rng.rng_numpy.choice(len(sorted_names))
                else:
                    target_idx = np.random.choice(len(sorted_names))
                target_names = [sorted_names[target_idx]]
            elif probe_pattern == "early_segments":
                # Focus on first few segments (critical for "always[0,T]" formulas)
                n_early = min(3, len(sorted_names))
                target_names = sorted_names[:n_early]
            elif probe_pattern == "late_segments":
                # Focus on last few segments
                n_late = min(3, len(sorted_names))
                target_names = sorted_names[-n_late:]
            else:
                target_names = sorted_names
                
            for name in target_names:
                lo, hi = self._ranges[name]
                range_size = hi - lo
                
                if boundary_type == "upper":
                    # Near upper boundary
                    result[name] = hi - margin * range_size
                elif boundary_type == "lower":
                    # Near lower boundary
                    result[name] = lo + margin * range_size
                elif boundary_type == "both":
                    # Randomly choose upper or lower
                    if self._rng:
                        if self._rng.rng_numpy.random() > 0.5:
                            result[name] = hi - margin * range_size
                        else:
                            result[name] = lo + margin * range_size
                    else:
                        if np.random.random() > 0.5:
                            result[name] = hi - margin * range_size
                        else:
                            result[name] = lo + margin * range_size
                            
        elif op_id == "temporal_pattern":
            # Create specific temporal patterns (increasing, decreasing, plateau, etc.)
            pattern_type = params.get("pattern", "increasing")  # "increasing", "decreasing", "plateau", "spike_early", "spike_late"
            intensity = params.get("intensity", 0.8)  # How pronounced the pattern is
            
            sorted_names = sorted(self._names)
            n_segments = len(sorted_names)
            
            if pattern_type == "increasing":
                # Monotonically increasing values
                for i, name in enumerate(sorted_names):
                    lo, hi = self._ranges[name]
                    # Linear interpolation from lo to hi based on position
                    target_val = lo + (hi - lo) * (i / max(1, n_segments - 1)) * intensity
                    result[name] = target_val
                    
            elif pattern_type == "decreasing":
                # Monotonically decreasing values
                for i, name in enumerate(sorted_names):
                    lo, hi = self._ranges[name]
                    target_val = hi - (hi - lo) * (i / max(1, n_segments - 1)) * intensity
                    result[name] = target_val
                    
            elif pattern_type == "plateau":
                # High plateau for first few segments, then drop
                plateau_length = min(params.get("plateau_segments", 2), n_segments)
                for i, name in enumerate(sorted_names):
                    lo, hi = self._ranges[name]
                    if i < plateau_length:
                        # High plateau
                        result[name] = hi * intensity + lo * (1 - intensity)
                    else:
                        # Lower values
                        result[name] = lo + (hi - lo) * (1 - intensity) * 0.5
                        
            elif pattern_type == "spike_early":
                # High spike in first segment, lower elsewhere
                for i, name in enumerate(sorted_names):
                    lo, hi = self._ranges[name]
                    if i == 0:
                        result[name] = hi * intensity + lo * (1 - intensity)
                    else:
                        result[name] = lo + (hi - lo) * (1 - intensity) * 0.3
                        
            elif pattern_type == "spike_late":
                # High spike in last segment
                for i, name in enumerate(sorted_names):
                    lo, hi = self._ranges[name]
                    if i == n_segments - 1:
                        result[name] = hi * intensity + lo * (1 - intensity)
                    else:
                        result[name] = lo + (hi - lo) * (1 - intensity) * 0.3
                        
        elif op_id == "stl_violation_focus":
            # Target specific patterns that commonly violate STL properties
            formula_type = params.get("formula_type", "always_less_than")  # "always_less_than", "eventually_greater_than", etc.
            critical_value = params.get("critical_value", None)  # The boundary value from STL formula
            violation_strategy = params.get("strategy", "boundary_cross")  # "boundary_cross", "sustained_violation"
            
            sorted_names = sorted(self._names)
            
            if formula_type == "always_less_than":
                # For "always y < critical_value", try to create violations
                # If critical_value is None, try to push toward upper bounds of the input ranges
                if critical_value is None:
                    # Adaptive approach: push some segments to their upper bounds
                    if violation_strategy == "boundary_cross":
                        n_violate = min(params.get("violation_segments", 2), len(sorted_names))
                        for i in range(n_violate):
                            name = sorted_names[i]
                            lo, hi = self._ranges[name]
                            # Push toward upper bound with some margin
                            result[name] = hi * 0.95 + lo * 0.05
                    elif violation_strategy == "sustained_violation":
                        for name in sorted_names:
                            lo, hi = self._ranges[name]
                            result[name] = hi * 0.9 + lo * 0.1
                else:
                    # Use the specific critical value (backward compatibility)
                    if violation_strategy == "boundary_cross":
                        # Make early segments slightly exceed the critical value
                        n_violate = min(params.get("violation_segments", 2), len(sorted_names))
                        for i in range(n_violate):
                            name = sorted_names[i]
                            lo, hi = self._ranges[name]
                            # Heuristic: assume output = input * scale_factor, try to exceed critical_value
                            # This is a rough heuristic - in practice, LLM would provide better guidance
                            estimated_scale = 2.0  # rough estimate for functions like y = x*2
                            violation_threshold = critical_value / estimated_scale
                            if violation_threshold >= lo and violation_threshold <= hi:
                                result[name] = min(hi, violation_threshold + 0.1)
                                
                    elif violation_strategy == "sustained_violation":
                        # Make multiple segments violate
                        for name in sorted_names:
                            lo, hi = self._ranges[name]
                            estimated_scale = 2.0
                            violation_threshold = critical_value / estimated_scale
                            if violation_threshold >= lo and violation_threshold <= hi:
                                result[name] = min(hi, violation_threshold + 0.05)
                            
        elif op_id == "segment_correlation":
            # Create correlations between adjacent segments (smoothness/discontinuity)
            correlation_type = params.get("correlation", "smooth")  # "smooth", "discontinuous", "alternating"
            strength = params.get("strength", 0.7)  # How strong the correlation is
            
            sorted_names = sorted(self._names)
            if len(sorted_names) > 1:
                # Start with first segment unchanged
                base_name = sorted_names[0]
                base_val = result[base_name]
                lo_base, hi_base = self._ranges[base_name]
                
                for i in range(1, len(sorted_names)):
                    name = sorted_names[i]
                    lo, hi = self._ranges[name]
                    prev_name = sorted_names[i-1]
                    prev_val = result[prev_name]
                    lo_prev, hi_prev = self._ranges[prev_name]
                    
                    # Normalize previous value to [0,1]
                    prev_normalized = (prev_val - lo_prev) / (hi_prev - lo_prev) if hi_prev > lo_prev else 0.5
                    
                    if correlation_type == "smooth":
                        # Make current segment similar to previous
                        target_val = lo + (hi - lo) * prev_normalized
                        result[name] = strength * target_val + (1 - strength) * result[name]
                        
                    elif correlation_type == "discontinuous":
                        # Make current segment opposite to previous
                        target_val = lo + (hi - lo) * (1 - prev_normalized)
                        result[name] = strength * target_val + (1 - strength) * result[name]
                        
                    elif correlation_type == "alternating":
                        # Alternate between high and low
                        if i % 2 == 0:
                            result[name] = strength * hi + (1 - strength) * result[name]
                        else:
                            result[name] = strength * lo + (1 - strength) * result[name]
        
        # Ensure bounds are respected
        return self._project_and_round(result)

    def _estimate_robustness(self, candidate: Dict[str, float]) -> float:
        """Provide a rough robustness estimate for the local sampler."""
        # Simple heuristic: closer to boundaries might have lower robustness
        # This is a placeholder - could be enhanced with ML models
        distances = []
        for name in self._names:
            lo, hi = self._ranges[name]
            value = candidate[name]
            # Distance to nearest boundary, normalized
            dist_to_boundary = min(value - lo, hi - value) / (hi - lo)
            distances.append(dist_to_boundary)
        
        # Average distance to boundaries, with some noise
        avg_distance = np.mean(distances)
        if self._rng:
            estimated = max(0.0, min(1.0, avg_distance + self._rng.rng_numpy.normal(0, 0.1)))
        else:
            estimated = max(0.0, min(1.0, avg_distance + np.random.normal(0, 0.1)))
        return estimated

    # --- end local sampling --------------------------------------------------

    def _call_json(self, payload: Dict[str, Any], schema_hint: Dict[str, str], operation_context: str = "unknown") -> Optional[LLMClientResult]:
        if self._client is None:
            logging.error("LLM client not initialized.")
            return None
        system = self.prompt_cfg.get("system_prefix", "You are an expert test-input planner. Reply with JSON only.")
        return self._client.generate_json(
            system_prompt=system,
            user_payload=payload,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            schema_hint=schema_hint,
            operation_context=operation_context,
        )

    # --- mapping & projection ------------------------------------------------

    def _norm_row_to_real(self, row: np.ndarray) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for i, n in enumerate(self._names):
            lo, hi = self._ranges[n]
            x = float(row[i])
            out[n] = lo + x * (hi - lo)
        return out

    def _real_to_normalized(self, real: Dict[str, float]) -> np.ndarray:
        nv = np.zeros((self._dimension,), dtype=float)
        for i, n in enumerate(self._names):
            lo, hi = self._ranges[n]
            v = float(real.get(n, (lo + hi) / 2.0))
            nv[i] = 0.0 if hi <= lo else (v - lo) / (hi - lo)
        return np.clip(nv, 0.0, 1.0)

    def _project_and_round(self, d: Dict[str, float]) -> Dict[str, float]:
        r = {}
        rounding = self._discipline.get("rounding", None)
        for n in self._names:
            lo, hi = self._ranges[n]
            v = float(d.get(n, (lo + hi) / 2.0))
            if v < lo: v = lo
            if v > hi: v = hi
            if isinstance(rounding, int):
                v = float(round(v, rounding))
            r[n] = v
        return r


    def _write_policy_snapshot(self):
        if not self._snap_dir:
            return
        path = os.path.join(self._snap_dir, f"rev_{int(self._policy_state.get('revision', 0)):04d}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._policy_state, f, ensure_ascii=False, indent=2, sort_keys=True)

    def _append_jsonl(self, filename: str, obj: Dict[str, Any]):
        if not self._snap_dir:
            return
        path = os.path.join(self._snap_dir, filename)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
