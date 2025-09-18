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

    # --- lifecycle -----------------------------------------------------------

    def setup(self, search_space: SearchSpace):
        super().setup(search_space)
        iv = self.search_space.input_vector
        self._names = list(iv.names)
        self._cand_seq = 0  # reset per run
        self._ranges = {k: (float(v[0]), float(v[1])) for k, v in iv.ranges.items()}
        self._dimension = int(iv.dimension)
        self._client = build_llm_client(
            provider=self.provider, model_name=self.model_name, api_key=self.api_key, **self.client_kwargs
        )
        self._client = build_llm_client(provider=self.provider, model_name=self.model_name, api_key=self.api_key, **self.client_kwargs)

        # initialize a minimal policy snapshot
        self._policy_state = {
            "$schema": self._schemas["policy"]["name"],
            "version": self._schemas["policy"]["version"],
            "policy_id": self._policy_id,
            "revision": 0,
            "parent_revision": None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "compat": {"input_names": self._names, "dimension": self._dimension},
            "discipline": self._discipline,
            "operators": [],
            "notes": "initial policy",
        }

        # prepare snapshot dir
        if self._snapshot_enabled:
            snap_dir = self._snapshot_dir_tmpl.format(run_id=self._run_id, policy_id=self._policy_id)
            os.makedirs(snap_dir, exist_ok=True)
            self._snap_dir = snap_dir
            self._write_policy_snapshot()  # rev_0000.json
        else:
            self._snap_dir = None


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

    # --- training (policy rethink using ALL history) -------------------------

    def train(self, I: np.ndarray, O: np.ndarray, remaining: float = 1.0, **kwargs) -> Dict[str, Any]:
        payload = self._make_update_payload(I, O)
        res = self._call_json(payload, schema_hint=self._schemas["policy_update"])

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

            payload = self._make_candidate_payload()
            res = self._call_json(payload, schema_hint=self._schemas["candidate"])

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
                    "seq": self._cand_seq,             # optional
                    "policy_revision": self._policy_revision,
                    "candidate": cand,                 # real-domain dict
                    "normalized": nv.tolist(),         # the [0,1]^d vector actually returned
                    "estimated_robustness": est
                })
            self._cand_seq += 1
            return nv, est, {"mode": self._mode, "policy_revision": self._policy_revision}

        # Mode 2 (baseline before sampler): uniform normalized
        nv = np.random.rand(self._dimension).astype(float)
        return nv, None, {"mode": self._mode, "policy_revision": self._policy_revision}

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

        # keep candidate prompt simple; history is fed mainly via train()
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
        p["current_policy"] = {
            "$schema": self._schemas["policy"]["name"],
            "version": self._schemas["policy"]["version"],
            "revision": self._policy_revision,
            "compat": {"input_names": self._names, "dimension": self._dimension},
            "discipline": self._discipline,
        }
        k = int(self._history_window.get("k_best", 10))
        n = int(self._history_window.get("last_n", 20))
        p["history"] = self._compact_from_arrays(I, O, best_k=k, last_n=n)
        p["ask"] = ["summarize patterns", "propose new policy", "suggest discipline tweaks"]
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

    # --- client call ---------------------------------------------------------

    def _call_json(self, payload: Dict[str, Any], schema_hint: Dict[str, str]) -> Optional[LLMClientResult]:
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
